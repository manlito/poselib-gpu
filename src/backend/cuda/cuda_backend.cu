// CUDA backend: split relpose / PnP kernels with fused block-level min-reduction (no select_kernel
// and no per-hypothesis score/sol scratch buffers). Uses pinned host staging and a dedicated stream.
#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "backend/cpu/kernels_cpu.h"

namespace jpo {

namespace {

typedef float real;
typedef uint32_t jpo_u32;
#define JPO_FN __device__ static inline
#define JPO_P
#define JPO_PTS const float* __restrict__
#define JPO_C(x) x##f
#define JPO_SQRT(x) sqrtf(x)
#define JPO_RSQRT(x) rsqrtf(x)
#define JPO_ABS(x) fabsf(x)
#define JPO_CBRT(x) cbrtf(x)
#define JPO_ACOS(x) acosf(x)
#define JPO_COS(x) cosf(x)
#define JPO_TOL 1.0e-6f
#define JPO_STURM_DEPTH 36
#include "kernels/kernels.inc"

struct Item {
  uint32_t first, n, problem, iter0, count;
  float inv_sq_thr, bound;
  uint32_t pre_k, pre_min, pad;
};
struct BlockBest {
  float score;
  uint32_t h;
  int32_t sol;
  uint32_t pad;
};

constexpr uint32_t kRelBlock = 64;
constexpr uint32_t kAbsBlock = 256;

template <uint32_t kBlock>
__device__ static inline void reduce_block(uint32_t lid, uint32_t tid_x, float sc, int s, BlockBest* out_slot) {
  __shared__ float sh_score[kBlock];
  __shared__ uint32_t sh_h[kBlock];
  __shared__ int sh_sol[kBlock];
  sh_score[lid] = s >= 0 ? sc : JPO_BIG;
  sh_h[lid] = tid_x;
  sh_sol[lid] = s;
  __syncthreads();
  for (uint32_t stride = kBlock >> 1; stride > 0; stride >>= 1) {
    if (lid < stride) {
      const int sb = sh_sol[lid + stride];
      if (sb >= 0) {
        const float sc_a = sh_score[lid];
        const float sc_b = sh_score[lid + stride];
        const int sa = sh_sol[lid];
        const uint32_t ha = sh_h[lid];
        const uint32_t hb = sh_h[lid + stride];
        if (sa < 0 || sc_b < sc_a || (sc_b == sc_a && hb < ha)) {
          sh_score[lid] = sc_b;
          sh_h[lid] = hb;
          sh_sol[lid] = sb;
        }
      }
    }
    __syncthreads();
  }
  if (lid == 0) {
    out_slot->score = sh_score[0];
    out_slot->h = sh_h[0];
    out_slot->sol = sh_sol[0];
    out_slot->pad = 0;
  }
}

// Separate entry points so PnP does not inherit the 5-point solver's register count and local stack.
__global__ void round_rel_kernel(const float* __restrict__ pts, const Item* __restrict__ items,
                                 BlockBest* __restrict__ out, uint32_t seed, uint32_t blocks_per_item) {
  const uint32_t x = blockIdx.x * kRelBlock + threadIdx.x;
  const uint32_t y = blockIdx.y;
  const Item it = items[y];
  int s = -1;
  float sc = JPO_BIG;
  if (x < it.count) {
    sc = jpo_rel_hypothesis(pts, it.first * JPO_REL_STRIDE, it.n, seed, it.problem, it.iter0 + x, it.inv_sq_thr,
                            it.bound, it.pre_k, it.pre_min, &s);
  }
  reduce_block<kRelBlock>(threadIdx.x, x, sc, s, &out[y * blocks_per_item + blockIdx.x]);
}

__global__ void __launch_bounds__(kAbsBlock)
    round_abs_kernel(const float* __restrict__ pts, const Item* __restrict__ items, BlockBest* __restrict__ out,
                     uint32_t seed, uint32_t blocks_per_item) {
  const uint32_t x = blockIdx.x * kAbsBlock + threadIdx.x;
  const uint32_t y = blockIdx.y;
  const Item it = items[y];
  int s = -1;
  float sc = JPO_BIG;
  if (x < it.count) {
    sc = jpo_abs_hypothesis(pts, it.first * JPO_ABS_STRIDE, it.n, seed, it.problem, it.iter0 + x, it.inv_sq_thr,
                            it.bound, it.pre_k, it.pre_min, &s);
  }
  reduce_block<kAbsBlock>(threadIdx.x, x, sc, s, &out[y * blocks_per_item + blockIdx.x]);
}

// The text of a CUDA error. cudaGetErrorString can return null: CUDA 13.4's static runtime does for
// cudaErrorInsufficientDriver (a driver older than the runtime), so the name, then the code, stands in.
std::string error_text(cudaError_t e) {
  if (const char* s = cudaGetErrorString(e)) return s;
  if (const char* s = cudaGetErrorName(e)) return s;
  return "error " + std::to_string(static_cast<int>(e));
}

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + what + ": " + error_text(e));
}

// A device buffer that only grows.
template <class T>
struct DeviceBuffer {
  T* ptr = nullptr;
  size_t cap = 0;
  ~DeviceBuffer() {
    if (ptr) cudaFree(ptr);
  }
  void ensure(size_t n) {
    if (n <= cap) return;
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    size_t c = cap ? cap : 1024;
    while (c < n) c *= 2;
    check(cudaMalloc(&ptr, c * sizeof(T)), "allocation");
    cap = c;
  }
};

// A pinned host buffer that only grows.
template <class T>
struct PinnedBuffer {
  T* ptr = nullptr;
  size_t cap = 0;
  ~PinnedBuffer() {
    if (ptr) cudaFreeHost(ptr);
  }
  void ensure(size_t n) {
    if (n <= cap) return;
    if (ptr) cudaFreeHost(ptr);
    ptr = nullptr;
    size_t c = cap ? cap : 1024;
    while (c < n) c *= 2;
    check(cudaHostAlloc(&ptr, c * sizeof(T), cudaHostAllocDefault), "pinned allocation");
    cap = c;
  }
};

const uint32_t kMaxItemsPerLaunch = 65535;  // CUDA gridDim.y limit

// Whether NVIDIA's driver is installed. On Windows the static CUDA 13 runtime crashes in its first call
// when nvcuda.dll is missing (a hosted runner with CUDA 13.4: an access violation in cudaGetDeviceCount,
// where CUDA 12.9 returns an error), so the driver is looked for first. Elsewhere the runtime reports it.
bool driver_present() {
#ifdef _WIN32
  HMODULE h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
  if (!h) return false;
  FreeLibrary(h);
#endif
  return true;
}

class CudaBackend final : public Backend {
 public:
  CudaBackend(uint32_t seed, uint32_t round) : seed_(seed), round_(round) {
    if (!driver_present()) throw std::runtime_error("CUDA: no NVIDIA driver (nvcuda.dll not found)");
    int count = 0;
    check(cudaGetDeviceCount(&count), "device count");
    if (count < 1) throw std::runtime_error("CUDA: no device");
    check(cudaSetDevice(0), "set device");
    check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream create");
  }
  ~CudaBackend() override {
    if (stream_) cudaStreamDestroy(stream_);
  }
  const char* name() const override { return "cuda"; }

  void set_points(Kind kind, const double* pts, size_t n_points) override {
    kind_ = kind;
    const size_t n = n_points * kind_stride(kind);
    const size_t sz = std::max<size_t>(n, 1);
    host_.ensure(sz);
    float* h = host_.ptr;
    h[0] = 0.0f;
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<float>(pts[i]);
    pts_.ensure(sz);
    check(cudaMemcpyAsync(pts_.ptr, h, sz * sizeof(float), cudaMemcpyHostToDevice, stream_), "upload");
  }

  uint32_t round_size(size_t, uint32_t) const override { return round_; }

  void run_round(const RoundItem* items, size_t n_items, RoundResult* out) override {
    if (n_items == 0) return;
    hitems_.ensure(n_items);
    uint32_t round = 1;
    for (size_t i = 0; i < n_items; ++i) {
      const RoundItem& it = items[i];
      Item& d = hitems_.ptr[i];
      d.first = it.first;
      d.n = it.n;
      d.problem = it.problem;
      d.iter0 = it.iter0;
      d.count = it.count;
      d.inv_sq_thr = static_cast<float>(it.inv_sq_thr);
      d.bound = it.bound >= kNoScore ? 3.0e38f : static_cast<float>(it.bound);
      d.pre_k = it.pre_k;
      d.pre_min = it.pre_min;
      d.pad = 0;
      round = std::max(round, it.count);
    }
    const bool rel = kind_ == Kind::Relative;
    const uint32_t blk = rel ? kRelBlock : kAbsBlock;
    const uint32_t blocks_per_item = (round + blk - 1) / blk;
    const size_t total_blocks = n_items * blocks_per_item;

    items_.ensure(n_items);
    blocks_.ensure(total_blocks);
    hblocks_.ensure(total_blocks);

    check(cudaMemcpyAsync(items_.ptr, hitems_.ptr, n_items * sizeof(Item), cudaMemcpyHostToDevice, stream_), "upload");
    for (size_t begin = 0; begin < n_items; begin += kMaxItemsPerLaunch) {
      const uint32_t count = static_cast<uint32_t>(std::min<size_t>(kMaxItemsPerLaunch, n_items - begin));
      const dim3 grid(blocks_per_item, count);
      if (rel) {
        round_rel_kernel<<<grid, kRelBlock, 0, stream_>>>(pts_.ptr, items_.ptr + begin,
                                                          blocks_.ptr + begin * blocks_per_item, seed_,
                                                          blocks_per_item);
      } else {
        round_abs_kernel<<<grid, kAbsBlock, 0, stream_>>>(pts_.ptr, items_.ptr + begin,
                                                          blocks_.ptr + begin * blocks_per_item, seed_,
                                                          blocks_per_item);
      }
    }
    check(cudaGetLastError(), "launch");
    check(cudaMemcpyAsync(hblocks_.ptr, blocks_.ptr, total_blocks * sizeof(BlockBest), cudaMemcpyDeviceToHost, stream_),
          "read-back");
    check(cudaStreamSynchronize(stream_), "sync");

    const float* pts = host_.ptr;
    const BlockBest* blks = hblocks_.ptr;
    for (size_t i = 0; i < n_items; ++i) {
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
      if (best_sol < 0) continue;
      float m[12];
      const int ok = rel ? kf::jpo_rel_model(pts, it.first * 4u, it.n, seed_, it.problem, it.iter0 + best_h, best_sol, m)
                         : kf::jpo_abs_model(pts, it.first * 5u, it.n, seed_, it.problem, it.iter0 + best_h, best_sol, m);
      if (ok) {
        out[i].score = static_cast<double>(best);
        out[i].sol = best_sol;
        for (int j = 0; j < 12; ++j) out[i].model[j] = static_cast<double>(m[j]);
      }
    }
  }

 private:
  uint32_t seed_, round_;
  Kind kind_ = Kind::Relative;
  cudaStream_t stream_ = nullptr;
  PinnedBuffer<float> host_;
  PinnedBuffer<Item> hitems_;
  PinnedBuffer<BlockBest> hblocks_;
  DeviceBuffer<float> pts_;
  DeviceBuffer<Item> items_;
  DeviceBuffer<BlockBest> blocks_;
};

}  // namespace

std::unique_ptr<Backend> make_cuda_backend(uint32_t seed, uint32_t round) {
  return std::unique_ptr<Backend>(new CudaBackend(seed, round));
}

}  // namespace jpo
