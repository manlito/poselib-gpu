// CPU backend: the kernels on all threads with SoA point buffers for SIMD-friendly 16-point
// block scoring, adaptive chunking (items are only subdivided when there are fewer items than
// threads), and deferred model re-solve (only the winning hypothesis per item is solved again).
#include <algorithm>
#include <cmath>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "backend/backend.h"
#include "backend/cpu/kernels_cpu.h"
#include "core/pool.h"

namespace jpo {

namespace {

const uint32_t kChunk = 32;
const uint32_t kMaxRound = 1024;

inline uint32_t ctz32(uint32_t m) {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanForward(&idx, m);
  return static_cast<uint32_t>(idx);
#else
  return static_cast<uint32_t>(__builtin_ctz(m));
#endif
}

struct Double {
  typedef double real;
  static inline uint32_t hash(uint32_t x) { return kd::jpo_hash(x); }
  static inline uint32_t sample_base(uint32_t s, uint32_t p, uint32_t it) { return kd::jpo_sample_base(s, p, it); }
  static inline void sample(uint32_t base, uint32_t n, int m, uint32_t* idx) { kd::jpo_sample(base, n, m, idx); }
  static inline int relpose_5pt(const real* b1, const real* b2, real* E) { return kd::jpo_relpose_5pt(b1, b2, E); }
  static inline void essential_poses(const real* E, real* P) { kd::jpo_essential_poses(E, P); }
  static inline int cheirality(const real* P, real b10, real b11, real b12, real b20, real b21, real b22) {
    return kd::jpo_cheirality(P, b10, b11, b12, b20, b21, b22);
  }
  static inline int p3p(const real* xs, const real* Xs, real* P) { return kd::jpo_p3p(xs, Xs, P); }
};

struct Float {
  typedef float real;
  static inline uint32_t hash(uint32_t x) { return kf::jpo_hash(x); }
  static inline uint32_t sample_base(uint32_t s, uint32_t p, uint32_t it) { return kf::jpo_sample_base(s, p, it); }
  static inline void sample(uint32_t base, uint32_t n, int m, uint32_t* idx) { kf::jpo_sample(base, n, m, idx); }
  static inline int relpose_5pt(const real* b1, const real* b2, real* E) { return kf::jpo_relpose_5pt(b1, b2, E); }
  static inline void essential_poses(const real* E, real* P) { kf::jpo_essential_poses(E, P); }
  static inline int cheirality(const real* P, real b10, real b11, real b12, real b20, real b21, real b22) {
    return kf::jpo_cheirality(P, b10, b11, b12, b20, b21, b22);
  }
  static inline int p3p(const real* xs, const real* Xs, real* P) { return kf::jpo_p3p(xs, Xs, P); }
};

template <class K>
class CpuBackend final : public Backend {
  typedef typename K::real real;

 public:
  CpuBackend(ThreadPool* pool, uint32_t seed, const char* name) : pool_(pool), seed_(seed), name_(name) {}
  const char* name() const override { return name_; }

  void set_points(Kind kind, const double* pts, size_t n_points) override {
    kind_ = kind;
    if (kind == Kind::Relative) {
      c0_.resize(n_points);
      c1_.resize(n_points);
      c2_.resize(n_points);
      c3_.resize(n_points);
      auto fill = [&](size_t lo, size_t hi) {
        real* x1 = c0_.data();
        real* y1 = c1_.data();
        real* x2 = c2_.data();
        real* y2 = c3_.data();
        for (size_t i = lo; i < hi; ++i) {
          const double* p = pts + 4 * i;
          x1[i] = static_cast<real>(p[0]);
          y1[i] = static_cast<real>(p[1]);
          x2[i] = static_cast<real>(p[2]);
          y2[i] = static_cast<real>(p[3]);
        }
      };
      if (n_points >= 65536) {
        const size_t blk = 16384;
        const size_t nb = (n_points + blk - 1) / blk;
        pool_->parallel_for(nb, [&](size_t b) { fill(b * blk, std::min((b + 1) * blk, n_points)); });
      } else {
        fill(0, n_points);
      }
    } else {
      c0_.resize(n_points);
      c1_.resize(n_points);
      c2_.resize(n_points);
      c3_.resize(n_points);
      c4_.resize(n_points);
      auto fill = [&](size_t lo, size_t hi) {
        real* px = c0_.data();
        real* py = c1_.data();
        real* pX = c2_.data();
        real* pY = c3_.data();
        real* pZ = c4_.data();
        for (size_t i = lo; i < hi; ++i) {
          const double* p = pts + 5 * i;
          px[i] = static_cast<real>(p[0]);
          py[i] = static_cast<real>(p[1]);
          pX[i] = static_cast<real>(p[2]);
          pY[i] = static_cast<real>(p[3]);
          pZ[i] = static_cast<real>(p[4]);
        }
      };
      if (n_points >= 65536) {
        const size_t blk = 16384;
        const size_t nb = (n_points + blk - 1) / blk;
        pool_->parallel_for(nb, [&](size_t b) { fill(b * blk, std::min((b + 1) * blk, n_points)); });
      } else {
        fill(0, n_points);
      }
    }
  }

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
    const Kind kind = kind_;
    const uint32_t seed = seed_;

    // Fast path: when there are enough problems to saturate all threads, run one task per problem.
    // Avoids building thousands of Chunk structs, keeps `best` tight across the whole round, and
    // solves the winning model at most once per problem.
    if (n_items >= 2 * threads || threads == 1) {
      pool_->parallel_for(n_items, [&](size_t i) {
        const RoundItem& it = items[i];
        const real sq_thr = static_cast<real>(1.0 / it.inv_sq_thr);
        const real bound = it.bound >= kNoScore ? static_cast<real>(kNoScore) : static_cast<real>(it.bound);
        real best_score = static_cast<real>(kNoScore);
        uint32_t best_iter = 0;
        int best_sol = -1;
        for (uint32_t h = 0; h < it.count; ++h) {
          int sol = -1;
          const real b = best_score < bound ? best_score : bound;
          const real sc = kind == Kind::Relative
                              ? rel_hyp(it.first, it.n, seed, it.problem, it.iter0 + h, sq_thr, b, it.pre_k, it.pre_min, &sol)
                              : abs_hyp(it.first, it.n, seed, it.problem, it.iter0 + h, sq_thr, b, it.pre_k, it.pre_min, &sol);
          if (sol >= 0 && sc < best_score) {
            best_score = sc;
            best_iter = it.iter0 + h;
            best_sol = sol;
          }
        }
        RoundResult& r = out[i];
        r.score = kNoScore;
        r.iter = 0;
        r.sol = -1;
        if (best_sol >= 0) {
          real m[12];
          const int ok = kind == Kind::Relative ? rel_model(it.first, it.n, seed, it.problem, best_iter, best_sol, m)
                                                : abs_model(it.first, it.n, seed, it.problem, best_iter, best_sol, m);
          if (ok) {
            r.score = static_cast<double>(best_score);
            r.iter = best_iter;
            r.sol = best_sol;
            for (int k = 0; k < 12; ++k) r.model[k] = static_cast<double>(m[k]);
          }
        }
      });
      return;
    }

    // Small batch: subdivide each problem into chunks so all cores participate.
    // Chunks only store (score, iter, sol); the winning model is re-solved once per problem after reduction.
    std::vector<Chunk>& chunks = chunks_;
    chunks.clear();
    for (size_t i = 0; i < n_items; ++i) {
      for (uint32_t s = 0; s < items[i].count; s += kChunk)
        chunks.push_back({static_cast<uint32_t>(i), items[i].iter0 + s, std::min(kChunk, items[i].count - s),
                          static_cast<real>(kNoScore), 0u, -1});
    }
    pool_->parallel_for(chunks.size(), [&](size_t c) {
      Chunk& ch = chunks[c];
      const RoundItem& it = items[ch.item];
      const real sq_thr = static_cast<real>(1.0 / it.inv_sq_thr);
      const real bound = it.bound >= kNoScore ? static_cast<real>(kNoScore) : static_cast<real>(it.bound);
      for (uint32_t h = 0; h < ch.count; ++h) {
        int sol = -1;
        const real b = ch.score < bound ? ch.score : bound;
        const real sc = kind == Kind::Relative
                            ? rel_hyp(it.first, it.n, seed, it.problem, ch.iter0 + h, sq_thr, b, it.pre_k, it.pre_min, &sol)
                            : abs_hyp(it.first, it.n, seed, it.problem, ch.iter0 + h, sq_thr, b, it.pre_k, it.pre_min, &sol);
        if (sol >= 0 && sc < ch.score) {
          ch.score = sc;
          ch.iter = ch.iter0 + h;
          ch.sol = sol;
        }
      }
    });
    for (size_t i = 0; i < n_items; ++i) {
      out[i].score = kNoScore;
      out[i].iter = 0;
      out[i].sol = -1;
    }
    for (const Chunk& ch : chunks) {  // in iteration order: a tie keeps the earlier hypothesis
      RoundResult& r = out[ch.item];
      if (ch.sol >= 0 && static_cast<double>(ch.score) < r.score) {
        r.score = ch.score;
        r.iter = ch.iter;
        r.sol = ch.sol;
      }
    }
    // Re-solve only the winning hypothesis per item.
    for (size_t i = 0; i < n_items; ++i) {
      RoundResult& r = out[i];
      if (r.sol < 0) continue;
      real m[12];
      const int ok = kind == Kind::Relative ? rel_model(items[i].first, items[i].n, seed, items[i].problem, r.iter, r.sol, m)
                                            : abs_model(items[i].first, items[i].n, seed, items[i].problem, r.iter, r.sol, m);
      if (ok) {
        for (int k = 0; k < 12; ++k) r.model[k] = static_cast<double>(m[k]);
      } else {
        r.score = kNoScore;
        r.sol = -1;
      }
    }
  }

 private:
  void rel_sample_soa(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, real* b1,
                      real* b2) const {
    uint32_t idx[5];
    K::sample(K::sample_base(seed, problem, iter), n, 5, idx);
    const real* x1s = c0_.data() + first;
    const real* y1s = c1_.data() + first;
    const real* x2s = c2_.data() + first;
    const real* y2s = c3_.data() + first;
    for (int k = 0; k < 5; ++k) {
      const uint32_t j = idx[k];
      const real x1 = x1s[j], y1 = y1s[j], x2 = x2s[j], y2 = y2s[j];
      const real i1 = real(1.0) / std::sqrt(x1 * x1 + y1 * y1 + real(1.0));
      const real i2 = real(1.0) / std::sqrt(x2 * x2 + y2 * y2 + real(1.0));
      b1[3 * k] = x1 * i1;
      b1[3 * k + 1] = y1 * i1;
      b1[3 * k + 2] = i1;
      b2[3 * k] = x2 * i2;
      b2[3 * k + 1] = y2 * i2;
      b2[3 * k + 2] = i2;
    }
  }

  void abs_sample_soa(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, real* xs,
                      real* Xs) const {
    uint32_t idx[5];
    K::sample(K::sample_base(seed, problem, iter), n, 3, idx);
    const real* pxs = c0_.data() + first;
    const real* pys = c1_.data() + first;
    const real* pXs = c2_.data() + first;
    const real* pYs = c3_.data() + first;
    const real* pZs = c4_.data() + first;
    for (int k = 0; k < 3; ++k) {
      const uint32_t j = idx[k];
      const real x = pxs[j], y = pys[j];
      const real inv = real(1.0) / std::sqrt(x * x + y * y + real(1.0));
      xs[3 * k] = x * inv;
      xs[3 * k + 1] = y * inv;
      xs[3 * k + 2] = inv;
      Xs[3 * k] = pXs[j];
      Xs[3 * k + 1] = pYs[j];
      Xs[3 * k + 2] = pZs[j];
    }
  }

  // SoA 16-point branchless SIMD Sampson scoring + bitmask cheirality only on passing lanes.
  real score_rel_soa(const real* P, const real* E, uint32_t first, uint32_t n, real sq_thr, real bound,
                     uint32_t start, uint32_t pre_k, uint32_t pre_min) const {
    const real* __restrict x1s = c0_.data() + first;
    const real* __restrict y1s = c1_.data() + first;
    const real* __restrict x2s = c2_.data() + first;
    const real* __restrict y2s = c3_.data() + first;
    const real e0 = E[0], e1 = E[1], e2 = E[2], e3 = E[3], e4 = E[4], e5 = E[5], e6 = E[6], e7 = E[7], e8 = E[8];
    real score = real(0.0);
    uint32_t inl = 0;
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
      uint32_t p0 = start + i;
      if (p0 >= n) p0 -= n;
      if (p0 + 16u <= n) {
        real c2s[16], dens[16];
        uint32_t mask = 0;
        const real* __restrict ax1 = x1s + p0;
        const real* __restrict ay1 = y1s + p0;
        const real* __restrict ax2 = x2s + p0;
        const real* __restrict ay2 = y2s + p0;
        for (uint32_t j = 0; j < 16u; ++j) {
          const real x1 = ax1[j], y1 = ay1[j], x2 = ax2[j], y2 = ay2[j];
          const real a0 = e0 * x1 + e1 * y1 + e2;
          const real a1 = e3 * x1 + e4 * y1 + e5;
          const real a2 = e6 * x1 + e7 * y1 + e8;
          const real b0 = e0 * x2 + e3 * y2 + e6;
          const real b1 = e1 * x2 + e4 * y2 + e7;
          const real Cc = x2 * a0 + y2 * a1 + a2;
          const real c2 = Cc * Cc;
          const real den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
          c2s[j] = c2;
          dens[j] = den;
          mask |= (c2 < den) ? (1u << j) : 0u;
        }
        real blk = real(16.0);
        while (mask) {
          const uint32_t j = ctz32(mask);
          mask &= mask - 1u;
          const real x1 = ax1[j], y1 = ay1[j], x2 = ax2[j], y2 = ay2[j];
          const real i1 = real(1.0) / std::sqrt(x1 * x1 + y1 * y1 + real(1.0));
          const real i2 = real(1.0) / std::sqrt(x2 * x2 + y2 * y2 + real(1.0));
          if (K::cheirality(P, x1 * i1, y1 * i1, i1, x2 * i2, y2 * i2, i2) != 0) {
            blk += c2s[j] / dens[j] - real(1.0);
            inl += 1u;
          }
        }
        score += blk;
      } else {
        for (uint32_t j = 0; j < 16u; ++j) {
          uint32_t pi = p0 + j;
          if (pi >= n) pi -= n;
          const real x1 = x1s[pi], y1 = y1s[pi], x2 = x2s[pi], y2 = y2s[pi];
          const real a0 = e0 * x1 + e1 * y1 + e2;
          const real a1 = e3 * x1 + e4 * y1 + e5;
          const real a2 = e6 * x1 + e7 * y1 + e8;
          const real b0 = e0 * x2 + e3 * y2 + e6;
          const real b1 = e1 * x2 + e4 * y2 + e7;
          const real Cc = x2 * a0 + y2 * a1 + a2;
          const real c2 = Cc * Cc;
          const real den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
          real add = real(1.0);
          if (c2 < den) {
            const real i1 = real(1.0) / std::sqrt(x1 * x1 + y1 * y1 + real(1.0));
            const real i2 = real(1.0) / std::sqrt(x2 * x2 + y2 * y2 + real(1.0));
            if (K::cheirality(P, x1 * i1, y1 * i1, i1, x2 * i2, y2 * i2, i2) != 0) {
              add = c2 / den;
              inl += 1u;
            }
          }
          score += add;
        }
      }
      if (score > bound) return score;
      if (i + 16u == pre_k && inl < pre_min) return static_cast<real>(kNoScore);
    }
    for (; i < n; ++i) {
      uint32_t pi = start + i;
      if (pi >= n) pi -= n;
      const real x1 = x1s[pi], y1 = y1s[pi], x2 = x2s[pi], y2 = y2s[pi];
      const real a0 = e0 * x1 + e1 * y1 + e2;
      const real a1 = e3 * x1 + e4 * y1 + e5;
      const real a2 = e6 * x1 + e7 * y1 + e8;
      const real b0 = e0 * x2 + e3 * y2 + e6;
      const real b1 = e1 * x2 + e4 * y2 + e7;
      const real Cc = x2 * a0 + y2 * a1 + a2;
      const real c2 = Cc * Cc;
      const real den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
      real add = real(1.0);
      if (c2 < den) {
        const real i1 = real(1.0) / std::sqrt(x1 * x1 + y1 * y1 + real(1.0));
        const real i2 = real(1.0) / std::sqrt(x2 * x2 + y2 * y2 + real(1.0));
        if (K::cheirality(P, x1 * i1, y1 * i1, i1, x2 * i2, y2 * i2, i2) != 0) {
          add = c2 / den;
          inl += 1u;
        }
      }
      score += add;
    }
    return score;
  }

  // SoA 16-point branchless SIMD reprojection scoring with zero divisions on outlier lanes.
  real score_abs_soa(const real* P, uint32_t first, uint32_t n, real sq_thr, real bound, uint32_t start,
                     uint32_t pre_k, uint32_t pre_min) const {
    const real* __restrict pxs = c0_.data() + first;
    const real* __restrict pys = c1_.data() + first;
    const real* __restrict pXs = c2_.data() + first;
    const real* __restrict pYs = c3_.data() + first;
    const real* __restrict pZs = c4_.data() + first;
    const real r0 = P[0], r1 = P[1], r2 = P[2], r3 = P[3], r4 = P[4], r5 = P[5], r6 = P[6], r7 = P[7], r8 = P[8];
    const real t0 = P[9], t1 = P[10], t2 = P[11];
    real score = real(0.0);
    uint32_t inl = 0;
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
      uint32_t p0 = start + i;
      if (p0 >= n) p0 -= n;
      if (p0 + 16u <= n) {
        real nums[16], dens[16];
        uint32_t mask = 0;
        const real* __restrict ax = pxs + p0;
        const real* __restrict ay = pys + p0;
        const real* __restrict aX = pXs + p0;
        const real* __restrict aY = pYs + p0;
        const real* __restrict aZ = pZs + p0;
        for (uint32_t j = 0; j < 16u; ++j) {
          const real X = aX[j], Y = aY[j], Z = aZ[j];
          const real z0 = r0 * X + r1 * Y + r2 * Z + t0;
          const real z1 = r3 * X + r4 * Y + r5 * Z + t1;
          const real z2 = r6 * X + r7 * Y + r8 * Z + t2;
          const real d0 = z0 - z2 * ax[j];
          const real d1 = z1 - z2 * ay[j];
          const real num = d0 * d0 + d1 * d1;
          const real den = z2 * z2 * sq_thr;
          nums[j] = num;
          dens[j] = den;
          mask |= (z2 > real(0.0) && num < den) ? (1u << j) : 0u;
        }
        if (mask == 0u) {
          score += real(16.0);
        } else {
          real blk = real(16.0);
          while (mask) {
            const uint32_t j = ctz32(mask);
            mask &= mask - 1u;
            blk += nums[j] / dens[j] - real(1.0);
            inl += 1u;
          }
          score += blk;
        }
      } else {
        for (uint32_t j = 0; j < 16u; ++j) {
          uint32_t pi = p0 + j;
          if (pi >= n) pi -= n;
          const real X = pXs[pi], Y = pYs[pi], Z = pZs[pi];
          const real z0 = r0 * X + r1 * Y + r2 * Z + t0;
          const real z1 = r3 * X + r4 * Y + r5 * Z + t1;
          const real z2 = r6 * X + r7 * Y + r8 * Z + t2;
          real e2 = real(1.0);
          if (z2 > real(0.0)) {
            const real d0 = z0 - z2 * pxs[pi];
            const real d1 = z1 - z2 * pys[pi];
            const real num = d0 * d0 + d1 * d1;
            const real den = z2 * z2 * sq_thr;
            if (num < den) {
              e2 = num / den;
              inl += 1u;
            }
          }
          score += e2;
        }
      }
      if (score > bound) return score;
      if (i + 16u == pre_k && inl < pre_min) return static_cast<real>(kNoScore);
    }
    for (; i < n; ++i) {
      uint32_t pi = start + i;
      if (pi >= n) pi -= n;
      const real X = pXs[pi], Y = pYs[pi], Z = pZs[pi];
      const real z0 = r0 * X + r1 * Y + r2 * Z + t0;
      const real z1 = r3 * X + r4 * Y + r5 * Z + t1;
      const real z2 = r6 * X + r7 * Y + r8 * Z + t2;
      real e2 = real(1.0);
      if (z2 > real(0.0)) {
        const real d0 = z0 - z2 * pxs[pi];
        const real d1 = z1 - z2 * pys[pi];
        const real num = d0 * d0 + d1 * d1;
        const real den = z2 * z2 * sq_thr;
        if (num < den) {
          e2 = num / den;
          inl += 1u;
        }
      }
      score += e2;
    }
    return score;
  }

  real rel_hyp(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, real sq_thr, real bound,
               uint32_t pre_k, uint32_t pre_min, int* best_sol) const {
    const uint32_t start = K::hash(K::sample_base(seed, problem, iter & ~31u) ^ 0x5bd1e995u) % n;
    real b1[15], b2[15], E[90];
    rel_sample_soa(first, n, seed, problem, iter, b1, b2);
    const int ns = K::relpose_5pt(b1, b2, E);
    real best = static_cast<real>(kNoScore);
    *best_sol = -1;
    for (int s = 0; s < ns; ++s) {
      const real* Es = E + 9 * s;
      real P4[48];
      K::essential_poses(Es, P4);
      for (int k = 0; k < 2; ++k) {
        const real* Pk = P4 + 24 * k;
        const real r0 = Pk[0] * b1[0] + Pk[1] * b1[1] + Pk[2] * b1[2];
        const real r1 = Pk[3] * b1[0] + Pk[4] * b1[1] + Pk[5] * b1[2];
        const real r2 = Pk[6] * b1[0] + Pk[7] * b1[1] + Pk[8] * b1[2];
        const real a = -(r0 * b2[0] + r1 * b2[1] + r2 * b2[2]);
        const real bb1 = -(r0 * Pk[9] + r1 * Pk[10] + r2 * Pk[11]);
        const real bb2 = b2[0] * Pk[9] + b2[1] * Pk[10] + b2[2] * Pk[11];
        const real l1 = bb1 - a * bb2;
        const real l2 = -a * bb1 + bb2;
        const real md = real(0.01) * (real(1.0) - a * a);
        int j = -1;
        if (l1 > md && l2 > md)
          j = 0;
        else if (-l1 > md && -l2 > md)
          j = 1;
        if (j < 0) continue;
        const real* Ps = Pk + 12 * j;
        int front = 1;
        for (int pt = 1; pt < 5; ++pt) {
          if (K::cheirality(Ps, b1[3 * pt], b1[3 * pt + 1], b1[3 * pt + 2], b2[3 * pt], b2[3 * pt + 1],
                            b2[3 * pt + 2]) == 0) {
            front = 0;
            break;
          }
        }
        if (front == 0) continue;
        const real sc = score_rel_soa(Ps, Es, first, n, sq_thr, best < bound ? best : bound, start, pre_k, pre_min);
        if (sc < best) {
          best = sc;
          *best_sol = 4 * s + 2 * k + j;
        }
      }
    }
    return best;
  }

  real abs_hyp(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, real sq_thr, real bound,
               uint32_t pre_k, uint32_t pre_min, int* best_sol) const {
    const uint32_t start = K::hash(K::sample_base(seed, problem, iter & ~31u) ^ 0x5bd1e995u) % n;
    real xs[9], Xs[9], P[48];
    abs_sample_soa(first, n, seed, problem, iter, xs, Xs);
    const int ns = K::p3p(xs, Xs, P);
    real best = static_cast<real>(kNoScore);
    *best_sol = -1;
    for (int s = 0; s < ns; ++s) {
      const real sc = score_abs_soa(P + 12 * s, first, n, sq_thr, best < bound ? best : bound, start, pre_k, pre_min);
      if (sc < best) {
        best = sc;
        *best_sol = s;
      }
    }
    return best;
  }

  int rel_model(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, int sol,
                real* model) const {
    real b1[15], b2[15], E[90];
    rel_sample_soa(first, n, seed, problem, iter, b1, b2);
    const int ns = K::relpose_5pt(b1, b2, E);
    if (sol < 0 || sol >= 4 * ns) return 0;
    real P4[48];
    const int s = sol / 4;
    const int k = sol - 4 * s;
    K::essential_poses(E + 9 * s, P4);
    for (int i = 0; i < 12; ++i) model[i] = P4[12 * k + i];
    return 1;
  }

  int abs_model(uint32_t first, uint32_t n, uint32_t seed, uint32_t problem, uint32_t iter, int sol,
                real* model) const {
    real xs[9], Xs[9], P[48];
    abs_sample_soa(first, n, seed, problem, iter, xs, Xs);
    const int ns = K::p3p(xs, Xs, P);
    if (sol < 0 || sol >= ns) return 0;
    for (int i = 0; i < 12; ++i) model[i] = P[12 * sol + i];
    return 1;
  }

  struct Chunk {
    uint32_t item, iter0, count;
    real score;
    uint32_t iter;
    int sol;
  };
  ThreadPool* pool_;
  uint32_t seed_;
  const char* name_;
  Kind kind_ = Kind::Relative;
  std::vector<real> c0_, c1_, c2_, c3_, c4_;
  std::vector<Chunk> chunks_;
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend(ThreadPool* pool, uint32_t seed, bool use_float) {
  if (use_float) return std::unique_ptr<Backend>(new CpuBackend<Float>(pool, seed, "cpu-float"));
  return std::unique_ptr<Backend>(new CpuBackend<Double>(pool, seed, "cpu"));
}

}  // namespace jpo
