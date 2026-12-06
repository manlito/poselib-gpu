// Metal backend: one compute dispatch per round with fused 256-thread workgroup min-reduction
// (entry.metal). Buffers use shared storage so points, items and block winners are never copied.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "backend/cpu/kernels_cpu.h"

extern const char kJpoMetalSource[];

namespace jpo {

namespace {

struct Item {
  uint32_t first, n, problem, iter0, count;
  float inv_sq_thr, bound;
  uint32_t pre_k, pre_min, pad;
};
struct Params {
  uint32_t seed, blocks_per_item;
};
struct BlockBest {
  float score;
  uint32_t h;
  int32_t sol;
  uint32_t pad;
};

// Upper bound of point evaluations (hypotheses x points) in one command buffer: keeps a dispatch well
// under the time after which the system cancels GPU work.
const uint64_t kWorkPerCommandBuffer = 6ull << 30;
const uint32_t kRelBlock = 64;
const uint32_t kAbsBlock = 256;

struct CachedPipelines {
  id<MTLComputePipelineState> pipe[2];
};

CachedPipelines get_pipelines(id<MTLDevice> device) {
  static std::mutex mu;
  static std::unordered_map<uint64_t, CachedPipelines> cache;
  const uint64_t key = device.registryID;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;

  MTLCompileOptions* opt = [MTLCompileOptions new];
  // MTLMathModeRelaxed enables fast FP optimizations while preserving IEEE NaN and Inf semantics.
  if (@available(macOS 15.0, iOS 18.0, *)) {
    opt.mathMode = MTLMathModeRelaxed;
  } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
  }
  NSError* err = nil;
  id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:kJpoMetalSource]
                                            options:opt
                                              error:&err];
  if (!lib)
    throw std::runtime_error(std::string("Metal: ") + (err ? err.localizedDescription.UTF8String : "compile failed"));
  CachedPipelines cp;
  const char* names[2] = {"jpo_round_rel", "jpo_round_abs"};
  for (int i = 0; i < 2; ++i) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
    if (!fn) throw std::runtime_error(std::string("Metal: missing function ") + names[i]);
    cp.pipe[i] = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!cp.pipe[i])
      throw std::runtime_error(std::string("Metal: ") +
                               (err ? err.localizedDescription.UTF8String : "pipeline failed"));
  }
  cache[key] = cp;
  return cp;
}

class MetalBackend final : public Backend {
 public:
  MetalBackend(uint32_t seed, uint32_t round) : seed_(seed), round_(round) {
    @autoreleasepool {
      device_ = MTLCreateSystemDefaultDevice();
      if (!device_) throw std::runtime_error("Metal: no device");
      queue_ = [device_ newCommandQueue];
      CachedPipelines cp = get_pipelines(device_);
      pipe_[0] = cp.pipe[0];
      pipe_[1] = cp.pipe[1];
    }
  }

  const char* name() const override { return "metal"; }

  void set_points(Kind kind, const double* pts, size_t n_points) override {
    kind_ = kind;
    const size_t n = n_points * kind_stride(kind);
    ensure(pts_, std::max<size_t>(n, 1) * sizeof(float));
    float* dst = static_cast<float*>(pts_.contents);
    if (n >= 262144) {
      const size_t blk = 65536;
      const size_t nb = (n + blk - 1) / blk;
      dispatch_apply(nb, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
        const size_t lo = b * blk;
        const size_t hi = std::min(lo + blk, n);
        for (size_t i = lo; i < hi; ++i) dst[i] = static_cast<float>(pts[i]);
      });
    } else {
      for (size_t i = 0; i < n; ++i) dst[i] = static_cast<float>(pts[i]);
    }
  }

  uint32_t round_size(size_t, uint32_t) const override { return round_; }

  void run_round(const RoundItem* items, size_t n_items, RoundResult* out) override {
    if (n_items == 0) return;
    @autoreleasepool {
      ensure(items_, n_items * sizeof(Item));
      Item* dst = static_cast<Item*>(items_.contents);
      uint32_t round = 1;
      for (size_t i = 0; i < n_items; ++i) {
        const RoundItem& it = items[i];
        dst[i].first = it.first;
        dst[i].n = it.n;
        dst[i].problem = it.problem;
        dst[i].iter0 = it.iter0;
        dst[i].count = it.count;
        dst[i].inv_sq_thr = static_cast<float>(it.inv_sq_thr);
        dst[i].bound = it.bound >= kNoScore ? 3.0e38f : static_cast<float>(it.bound);
        dst[i].pre_k = it.pre_k;
        dst[i].pre_min = it.pre_min;
        dst[i].pad = 0;
        round = std::max(round, it.count);
      }
      const bool rel = kind_ == Kind::Relative;
      const uint32_t blk = rel ? kRelBlock : kAbsBlock;
      const uint32_t blocks_per_item = (round + blk - 1) / blk;
      ensure(blocks_, n_items * blocks_per_item * sizeof(BlockBest));
      Params prm = {seed_, blocks_per_item};
      const int k = rel ? 0 : 1;

      std::vector<std::pair<size_t, size_t>> chunks;
      for (size_t begin = 0; begin < n_items;) {
        uint64_t work = 0;
        size_t end = begin;
        while (end < n_items) {
          const uint64_t w = static_cast<uint64_t>(items[end].count) * std::max<uint32_t>(items[end].n, 64);
          if (end > begin && work + w > kWorkPerCommandBuffer) break;
          work += w;
          ++end;
        }
        chunks.emplace_back(begin, end);
        begin = end;
      }

      id<MTLCommandBuffer> last = nil;
      std::vector<id<MTLCommandBuffer>> all;
      all.reserve(chunks.size());
      for (const auto& ch : chunks) {
        const size_t count = ch.second - ch.first;
        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBuffer:pts_ offset:0 atIndex:0];
        [enc setBuffer:items_ offset:ch.first * sizeof(Item) atIndex:1];
        [enc setBuffer:blocks_ offset:ch.first * blocks_per_item * sizeof(BlockBest) atIndex:2];
        [enc setBytes:&prm length:sizeof(prm) atIndex:3];
        [enc setComputePipelineState:pipe_[k]];
        [enc dispatchThreadgroups:MTLSizeMake(blocks_per_item, count, 1)
            threadsPerThreadgroup:MTLSizeMake(blk, 1, 1)];
        [enc endEncoding];
        [cb commit];
        all.push_back(cb);
        last = cb;
      }
      [last waitUntilCompleted];
      for (id<MTLCommandBuffer> cb : all) {
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error)
          throw std::runtime_error(std::string("Metal: ") +
                                   (cb.error ? cb.error.localizedDescription.UTF8String : "command buffer failed"));
      }

      const float* pts = static_cast<const float*>(pts_.contents);
      const BlockBest* blks = static_cast<const BlockBest*>(blocks_.contents);
      const uint32_t seed = seed_;
      auto finalize_item = [&](size_t i) {
        const RoundItem& it = items[i];
        const BlockBest* row = blks + i * blocks_per_item;
        float best = 3.0e38f;
        uint32_t best_h = 0;
        int32_t best_sol = -1;
        for (uint32_t b = 0; b < blocks_per_item; ++b) {
          const int32_t s = row[b].sol;
          const float sc = row[b].score;
          if (s >= 0 && (best_sol < 0 || sc < best || (sc == best && row[b].h < best_h))) {
            best = sc;
            best_h = row[b].h;
            best_sol = s;
          }
        }
        out[i].score = kNoScore;
        out[i].iter = it.iter0 + best_h;
        out[i].sol = -1;
        if (best_sol < 0) return;
        float m[12];
        int ok = rel ? kf::jpo_rel_model(pts, it.first * 4u, it.n, seed, it.problem, it.iter0 + best_h, best_sol, m)
                     : kf::jpo_abs_model(pts, it.first * 5u, it.n, seed, it.problem, it.iter0 + best_h, best_sol, m);
        if (ok) {
          out[i].score = static_cast<double>(best);
          out[i].sol = best_sol;
          for (int j = 0; j < 12; ++j) out[i].model[j] = static_cast<double>(m[j]);
        }
      };
      if (n_items >= 64) {
        dispatch_apply(n_items, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
          finalize_item(i);
        });
      } else {
        for (size_t i = 0; i < n_items; ++i) finalize_item(i);
      }
    }
  }

 private:
  void ensure(id<MTLBuffer> __strong& buf, size_t bytes) {
    if (buf && buf.length >= bytes) return;
    size_t cap = buf ? buf.length : 4096;
    while (cap < bytes) cap *= 2;
    buf = [device_ newBufferWithLength:cap options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error("Metal: out of memory");
  }

  uint32_t seed_, round_;
  Kind kind_ = Kind::Relative;
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLComputePipelineState> pipe_[2];
  id<MTLBuffer> pts_ = nil, items_ = nil, blocks_ = nil;
};

}  // namespace

std::unique_ptr<Backend> make_metal_backend(uint32_t seed, uint32_t round) {
  return std::unique_ptr<Backend>(new MetalBackend(seed, round));
}

}  // namespace jpo
