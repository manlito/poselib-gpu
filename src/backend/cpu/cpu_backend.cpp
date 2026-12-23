// CPU backend: the hypotheses of a round on all threads. A problem is only subdivided into chunks when
// there are fewer problems than threads. The work itself is hypotheses.inc (double solvers four samples
// at a time, float scores), in the build that fits the processor; `cpu_float` runs the shared kernels as
// they are in float instead, which is what the GPU backends are tested against.
#include <algorithm>
#include <cmath>
#include <vector>

#include "backend/backend.h"
#include "backend/cpu/hypotheses.h"
#include "backend/cpu/kernels_cpu.h"
#include "core/pool.h"

namespace jpo {

namespace {

const uint32_t kChunk = 32;
const uint32_t kMaxRound = 1024;

const CpuHypotheses& pick_hypotheses() {
#ifdef JPO_HAVE_AVX2_BUILD
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return kCpuHypothesesAvx2;
#endif
  return kCpuHypothesesBase;
}

// The rounds of both CPU backends; run(item, iter0, count, best) does the work.
class CpuRounds : public Backend {
 public:
  explicit CpuRounds(ThreadPool* pool) : pool_(pool) {}

  // Rounds double in size (32, 32, 64, 128, ... kMaxRound): an easy problem stops after little work and
  // a hard one is not slowed by a synchronization every few microseconds. With fewer problems than
  // threads, a round is widened so that every thread has a chunk.
  uint32_t round_size(size_t n_active, uint32_t iters) const override {
    const size_t threads = static_cast<size_t>(pool_->size());
    const size_t spread = n_active >= threads ? 1 : (threads + n_active - 1) / std::max<size_t>(n_active, 1);
    const uint32_t base = std::min(kMaxRound, std::max(kChunk, iters / kChunk * kChunk));
    return base * static_cast<uint32_t>(spread);
  }

  void run_round(const RoundItem* items, size_t n_items, RoundResult* out) override {
    if (n_items == 0) return;
    const size_t threads = static_cast<size_t>(pool_->size());
    // Enough problems to occupy every thread: one task per problem, so the best score so far bounds the
    // whole round.
    if (n_items >= 2 * threads || threads == 1) {
      pool_->parallel_for(n_items, [&](size_t i) {
        CpuBest best;
        run(items[i], items[i].iter0, items[i].count, &best);
        store(best, &out[i]);
      });
      return;
    }
    chunks_.clear();
    for (size_t i = 0; i < n_items; ++i) {
      for (uint32_t s = 0; s < items[i].count; s += kChunk) {
        Chunk ch;
        ch.item = static_cast<uint32_t>(i);
        ch.iter0 = items[i].iter0 + s;
        ch.count = std::min(kChunk, items[i].count - s);
        chunks_.push_back(ch);
      }
    }
    pool_->parallel_for(chunks_.size(), [&](size_t c) {
      Chunk& ch = chunks_[c];
      CpuBest best;  // on the stack: neighbouring chunks share cache lines
      run(items[ch.item], ch.iter0, ch.count, &best);
      ch.best = best;
    });
    for (size_t i = 0; i < n_items; ++i) store(CpuBest(), &out[i]);
    for (const Chunk& ch : chunks_)  // in iteration order: a tie keeps the earlier hypothesis
      if (ch.best.found && ch.best.score < out[ch.item].score) store(ch.best, &out[ch.item]);
  }

 protected:
  virtual void run(const RoundItem& item, uint32_t iter0, uint32_t count, CpuBest* best) const = 0;

  // fn(lo, hi) over the points, on all threads when there are many.
  template <class Fn>
  void for_points(size_t n_points, Fn fn) {
    const size_t blk = 16384;
    if (n_points < 4 * blk) return fn(size_t(0), n_points);
    pool_->parallel_for((n_points + blk - 1) / blk,
                        [&](size_t b) { fn(b * blk, std::min((b + 1) * blk, n_points)); });
  }

 private:
  static void store(const CpuBest& best, RoundResult* r) {
    r->score = best.found ? best.score : kNoScore;
    r->iter = best.iter;
    r->sol = best.found ? 0 : -1;
    if (best.found) std::copy(best.model, best.model + 12, r->model);
  }

  struct Chunk {
    uint32_t item, iter0, count;
    CpuBest best;
  };
  ThreadPool* pool_;
  std::vector<Chunk> chunks_;
};

class CpuBackend final : public CpuRounds {
 public:
  CpuBackend(ThreadPool* pool, uint32_t seed) : CpuRounds(pool), hyp_(pick_hypotheses()), seed_(seed) {}
  const char* name() const override { return "cpu"; }

  void set_points(Kind kind, const double* pts, size_t n_points) override {
    kind_ = kind;
    p_.pts = pts;
    const int stride = kind_stride(kind);
    const int columns = kind == Kind::Relative ? 6 : 5;
    for (int c = 0; c < columns; ++c) {
      if (col_[c].size() < n_points) col_[c].resize(n_points);
      p_.col[c] = col_[c].data();
    }
    for_points(n_points, [&](size_t lo, size_t hi) {
      float* c[6] = {};
      for (int k = 0; k < columns; ++k) c[k] = col_[k].data();
      if (kind == Kind::Relative) {
        for (size_t i = lo; i < hi; ++i) {
          const double* p = pts + stride * i;
          const float x1 = static_cast<float>(p[0]), y1 = static_cast<float>(p[1]);
          const float x2 = static_cast<float>(p[2]), y2 = static_cast<float>(p[3]);
          c[0][i] = x1;
          c[1][i] = y1;
          c[2][i] = x2;
          c[3][i] = y2;
          c[4][i] = 1.0f / std::sqrt(x1 * x1 + y1 * y1 + 1.0f);
          c[5][i] = 1.0f / std::sqrt(x2 * x2 + y2 * y2 + 1.0f);
        }
      } else {
        for (size_t i = lo; i < hi; ++i) {
          const double* p = pts + stride * i;
          for (int k = 0; k < 5; ++k) c[k][i] = static_cast<float>(p[k]);
        }
      }
    });
  }

 private:
  void run(const RoundItem& item, uint32_t iter0, uint32_t count, CpuBest* best) const override {
    (kind_ == Kind::Relative ? hyp_.relative : hyp_.absolute)(p_, item, seed_, iter0, count, best);
  }

  const CpuHypotheses& hyp_;
  uint32_t seed_;
  Kind kind_ = Kind::Relative;
  CpuPoints p_;
  std::vector<float> col_[6];
};

class CpuFloatBackend final : public CpuRounds {
 public:
  CpuFloatBackend(ThreadPool* pool, uint32_t seed) : CpuRounds(pool), seed_(seed) {}
  const char* name() const override { return "cpu-float"; }

  void set_points(Kind kind, const double* pts, size_t n_points) override {
    kind_ = kind;
    const size_t stride = static_cast<size_t>(kind_stride(kind));
    pts_.resize(n_points * stride);
    for_points(n_points, [&](size_t lo, size_t hi) {
      for (size_t i = lo * stride; i < hi * stride; ++i) pts_[i] = static_cast<float>(pts[i]);
    });
  }

 private:
  void run(const RoundItem& it, uint32_t iter0, uint32_t count, CpuBest* best) const override {
    const bool rel = kind_ == Kind::Relative;
    const uint32_t off = it.first * static_cast<uint32_t>(kind_stride(kind_));
    const float inv = static_cast<float>(it.inv_sq_thr);
    int best_sol = -1;
    for (uint32_t h = iter0; h < iter0 + count; ++h) {
      const float bound = static_cast<float>(std::min(best->score, it.bound));
      int sol = -1;
      const float sc = (rel ? kf::jpo_rel_hypothesis : kf::jpo_abs_hypothesis)(
          pts_.data(), off, it.n, seed_, it.problem, h, inv, bound, it.pre_k, it.pre_min, &sol);
      if (sol >= 0 && sc < best->score) {
        best->score = sc;
        best->iter = h;
        best_sol = sol;
      }
    }
    if (best_sol < 0) return;
    float m[12];
    best->found = (rel ? kf::jpo_rel_model : kf::jpo_abs_model)(pts_.data(), off, it.n, seed_, it.problem, best->iter,
                                                               best_sol, m) != 0;
    for (int k = 0; k < 12; ++k) best->model[k] = m[k];
  }

  uint32_t seed_;
  Kind kind_ = Kind::Relative;
  std::vector<float> pts_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(ThreadPool* pool, uint32_t seed, bool use_float) {
  if (use_float) return std::unique_ptr<Backend>(new CpuFloatBackend(pool, seed));
  return std::unique_ptr<Backend>(new CpuBackend(pool, seed));
}

}  // namespace jpo
