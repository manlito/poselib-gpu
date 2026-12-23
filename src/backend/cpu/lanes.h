// Fixed-width vectors for the CPU kernels: 4 doubles (F64) and 8 floats (F32), one AVX register or a
// pair of SSE, NEON or WebAssembly ones. GCC and Clang vector types where the compiler has them, plain
// arrays elsewhere (MSVC). The pair is spelled out: left to split a 32-byte vector type itself, GCC
// compares and selects lane by lane. Everything here has internal linkage: the .inc files are compiled once per
// instruction set and no inline function of one build may be linked into another.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if (defined(__GNUC__) || defined(__clang__)) && !defined(JPO_PLAIN_LANES)
#define JPO_VECTOR_TYPES 1
#ifndef __AVX__
#define JPO_VECTOR_PAIRS 1
#endif
#endif
#if defined(__AVX__)
#include <immintrin.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define JPO_INLINE static __forceinline
#define JPO_INLINE_MEMBER __forceinline
#define JPO_LAMBDA_INLINE
#else
#define JPO_LAMBDA_INLINE __attribute__((always_inline))
#define JPO_INLINE static inline __attribute__((always_inline))
#define JPO_INLINE_MEMBER inline __attribute__((always_inline))
#endif

namespace jpo {
namespace {

const int kLanes = 4;   // F64
const int kFloats = 8;  // F32

#if defined(JPO_VECTOR_TYPES) && !defined(JPO_VECTOR_PAIRS)
typedef double F64 __attribute__((vector_size(32)));
typedef int64_t M64 __attribute__((vector_size(32)));  // lane masks: 0 or -1
typedef float F32 __attribute__((vector_size(32)));
typedef int32_t M32 __attribute__((vector_size(32)));

JPO_INLINE F64 f64(double x) { return F64{x, x, x, x}; }
JPO_INLINE M64 m64(int64_t x) { return M64{x, x, x, x}; }
JPO_INLINE F32 f32(float x) { return F32{x, x, x, x, x, x, x, x}; }
JPO_INLINE F64 sel(M64 m, F64 a, F64 b) { return m ? a : b; }
JPO_INLINE F32 sel(M32 m, F32 a, F32 b) { return m ? a : b; }
#elif defined(JPO_VECTOR_PAIRS)
typedef double D2 __attribute__((vector_size(16)));
typedef int64_t L2 __attribute__((vector_size(16)));
typedef float S4 __attribute__((vector_size(16)));
typedef int32_t I4 __attribute__((vector_size(16)));
template <class V, class T>
struct Pair {
  V lo, hi;
  T& operator[](int i) { return reinterpret_cast<T*>(this)[i]; }
  const T& operator[](int i) const { return reinterpret_cast<const T*>(this)[i]; }
};
typedef Pair<D2, double> F64;
typedef Pair<L2, int64_t> M64;
typedef Pair<S4, float> F32;
typedef Pair<I4, int32_t> M32;
JPO_INLINE F64 f64(double x) { return {D2{x, x}, D2{x, x}}; }
JPO_INLINE M64 m64(int64_t x) { return {L2{x, x}, L2{x, x}}; }
JPO_INLINE F32 f32(float x) { return {S4{x, x, x, x}, S4{x, x, x, x}}; }
#define JPO_PAIR_OP(op)                                                  \
  template <class V, class T>                                            \
  JPO_INLINE Pair<V, T> operator op(const Pair<V, T>& a, const Pair<V, T>& b) { \
    return {a.lo op b.lo, a.hi op b.hi};                                 \
  }                                                                      \
  template <class V, class T>                                            \
  JPO_INLINE Pair<V, T>& operator op##=(Pair<V, T>& a, const Pair<V, T>& b) { \
    a.lo = a.lo op b.lo;                                                 \
    a.hi = a.hi op b.hi;                                                 \
    return a;                                                            \
  }
JPO_PAIR_OP(+)
JPO_PAIR_OP(-)
JPO_PAIR_OP(*)
JPO_PAIR_OP(/)
JPO_PAIR_OP(&)
JPO_PAIR_OP(|)
JPO_PAIR_OP(^)
#undef JPO_PAIR_OP
#define JPO_PAIR_CMP(op)                                                                                          \
  JPO_INLINE M64 operator op(const F64& a, const F64& b) { return {(L2)(a.lo op b.lo), (L2)(a.hi op b.hi)}; }     \
  JPO_INLINE M32 operator op(const F32& a, const F32& b) { return {(I4)(a.lo op b.lo), (I4)(a.hi op b.hi)}; }
JPO_PAIR_CMP(<)
JPO_PAIR_CMP(>)
JPO_PAIR_CMP(<=)
JPO_PAIR_CMP(>=)
#undef JPO_PAIR_CMP
template <class V, class T>
JPO_INLINE Pair<V, T> operator-(const Pair<V, T>& a) {
  return {-a.lo, -a.hi};
}
JPO_INLINE M64 operator~(const M64& a) { return {~a.lo, ~a.hi}; }
JPO_INLINE F64 sel(const M64& m, const F64& a, const F64& b) {
  return {(D2)((m.lo & (L2)a.lo) | (~m.lo & (L2)b.lo)), (D2)((m.hi & (L2)a.hi) | (~m.hi & (L2)b.hi))};
}
JPO_INLINE F32 sel(const M32& m, const F32& a, const F32& b) {
  return {(S4)((m.lo & (I4)a.lo) | (~m.lo & (I4)b.lo)), (S4)((m.hi & (I4)a.hi) | (~m.hi & (I4)b.hi))};
}
#else
template <class T, int N>
struct Lanes {
  T v[N];
  T& operator[](int i) { return v[i]; }
  const T& operator[](int i) const { return v[i]; }
};
typedef Lanes<double, 4> F64;
typedef Lanes<int64_t, 4> M64;
typedef Lanes<float, 8> F32;
typedef Lanes<int32_t, 8> M32;
template <class T, int N>
JPO_INLINE Lanes<T, N> splat(T x) {
  Lanes<T, N> r;
  for (int i = 0; i < N; ++i) r.v[i] = x;
  return r;
}
JPO_INLINE F64 f64(double x) { return splat<double, 4>(x); }
JPO_INLINE M64 m64(int64_t x) { return splat<int64_t, 4>(x); }
JPO_INLINE F32 f32(float x) { return splat<float, 8>(x); }
#define JPO_LANE_OP(op)                                                      \
  template <class T, int N>                                                  \
  JPO_INLINE Lanes<T, N> operator op(const Lanes<T, N>& a, const Lanes<T, N>& b) { \
    Lanes<T, N> r;                                                           \
    for (int i = 0; i < N; ++i) r.v[i] = a.v[i] op b.v[i];                   \
    return r;                                                                \
  }
JPO_LANE_OP(+)
JPO_LANE_OP(-)
JPO_LANE_OP(*)
JPO_LANE_OP(/)
JPO_LANE_OP(&)
JPO_LANE_OP(|)
#undef JPO_LANE_OP
#define JPO_LANE_CMP(op)                                      \
  JPO_INLINE M64 operator op(const F64& a, const F64& b) {    \
    M64 r;                                                    \
    for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] op b.v[i] ? -1 : 0; \
    return r;                                                 \
  }                                                           \
  JPO_INLINE M32 operator op(const F32& a, const F32& b) {    \
    M32 r;                                                    \
    for (int i = 0; i < 8; ++i) r.v[i] = a.v[i] op b.v[i] ? -1 : 0; \
    return r;                                                 \
  }
JPO_LANE_CMP(<)
JPO_LANE_CMP(>)
JPO_LANE_CMP(<=)
JPO_LANE_CMP(>=)
#undef JPO_LANE_CMP
template <class T, int N>
JPO_INLINE Lanes<T, N> operator-(const Lanes<T, N>& a) {
  Lanes<T, N> r;
  for (int i = 0; i < N; ++i) r.v[i] = -a.v[i];
  return r;
}
JPO_INLINE M64 operator~(const M64& a) {
  M64 r;
  for (int i = 0; i < 4; ++i) r.v[i] = ~a.v[i];
  return r;
}
JPO_INLINE M64 operator^(const M64& a, const M64& b) {
  M64 r;
  for (int i = 0; i < 4; ++i) r.v[i] = a.v[i] ^ b.v[i];
  return r;
}
#define JPO_LANE_ASSIGN(op)                                                 \
  template <class T, int N>                                                 \
  JPO_INLINE Lanes<T, N>& operator op##=(Lanes<T, N>& a, const Lanes<T, N>& b) { \
    a = a op b;                                                             \
    return a;                                                               \
  }
JPO_LANE_ASSIGN(+)
JPO_LANE_ASSIGN(-)
JPO_LANE_ASSIGN(*)
JPO_LANE_ASSIGN(&)
JPO_LANE_ASSIGN(|)
#undef JPO_LANE_ASSIGN
JPO_INLINE F64 sel(const M64& m, const F64& a, const F64& b) {
  F64 r;
  for (int i = 0; i < 4; ++i) r.v[i] = m.v[i] ? a.v[i] : b.v[i];
  return r;
}
JPO_INLINE F32 sel(const M32& m, const F32& a, const F32& b) {
  F32 r;
  for (int i = 0; i < 8; ++i) r.v[i] = m.v[i] ? a.v[i] : b.v[i];
  return r;
}
#endif

JPO_INLINE F64 vabs(F64 a) {
#if defined(JPO_VECTOR_PAIRS)
  const L2 m = {0x7fffffffffffffffLL, 0x7fffffffffffffffLL};
  return {(D2)((L2)a.lo & m), (D2)((L2)a.hi & m)};
#elif defined(JPO_VECTOR_TYPES)
  return (F64)((M64)a & m64(0x7fffffffffffffffLL));
#else
  return sel(a < f64(0.0), -a, a);
#endif
}

JPO_INLINE F32 loadf(const float* p) {
  F32 r;
  std::memcpy(&r, p, sizeof(r));
  return r;
}

JPO_INLINE F64 load(const double* p) {
  F64 r;
  std::memcpy(&r, p, sizeof(r));
  return r;
}

// Column c of four rows of `stride` doubles.
JPO_INLINE F64 column(const double* p, int stride, int c) {
#if defined(JPO_VECTOR_PAIRS)
  return {D2{p[c], p[stride + c]}, D2{p[2 * stride + c], p[3 * stride + c]}};
#else
  return F64{p[c], p[stride + c], p[2 * stride + c], p[3 * stride + c]};
#endif
}

// The first four columns of four rows.
JPO_INLINE void columns4(const double* p, int stride, F64 out[4]) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  const __m256d a = _mm256_loadu_pd(p), b = _mm256_loadu_pd(p + stride), c = _mm256_loadu_pd(p + 2 * stride),
                d = _mm256_loadu_pd(p + 3 * stride);
  const __m256d ab0 = _mm256_unpacklo_pd(a, b), ab1 = _mm256_unpackhi_pd(a, b), cd0 = _mm256_unpacklo_pd(c, d),
                cd1 = _mm256_unpackhi_pd(c, d);
  out[0] = (F64)_mm256_permute2f128_pd(ab0, cd0, 0x20);
  out[1] = (F64)_mm256_permute2f128_pd(ab1, cd1, 0x20);
  out[2] = (F64)_mm256_permute2f128_pd(ab0, cd0, 0x31);
  out[3] = (F64)_mm256_permute2f128_pd(ab1, cd1, 0x31);
#else
  for (int c = 0; c < 4; ++c) out[c] = column(p, stride, c);
#endif
}

JPO_INLINE double sum(F64 a) { return (a[0] + a[2]) + (a[1] + a[3]); }

JPO_INLINE F64 vsqrt(F64 a) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  return (F64)_mm256_sqrt_pd((__m256d)a);
#elif defined(JPO_VECTOR_TYPES) && defined(__SSE2__)
  __m128d h[2];
  std::memcpy(h, &a, sizeof(a));
  h[0] = _mm_sqrt_pd(h[0]);
  h[1] = _mm_sqrt_pd(h[1]);
  std::memcpy(&a, h, sizeof(a));
  return a;
#elif defined(JPO_VECTOR_TYPES) && defined(__aarch64__) && defined(__ARM_NEON)
  float64x2_t h[2];
  std::memcpy(h, &a, sizeof(a));
  h[0] = vsqrtq_f64(h[0]);
  h[1] = vsqrtq_f64(h[1]);
  std::memcpy(&a, h, sizeof(a));
  return a;
#else
  for (int i = 0; i < kLanes; ++i) a[i] = std::sqrt(a[i]);
  return a;
#endif
}

// One bit per lane: its sign, so any negative number counts as set.
JPO_INLINE int bits(M64 m) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  return _mm256_movemask_pd((__m256d)m);
#elif defined(JPO_VECTOR_TYPES) && defined(__SSE2__)
  __m128d h[2];
  std::memcpy(h, &m, sizeof(m));
  return _mm_movemask_pd(h[0]) | (_mm_movemask_pd(h[1]) << 2);
#elif defined(JPO_VECTOR_TYPES) && defined(__aarch64__) && defined(__ARM_NEON)
  static const int64_t w[4] = {1, 2, 4, 8};
  int64x2_t h[2];
  std::memcpy(h, &m, sizeof(m));
  h[0] = vandq_s64(vshrq_n_s64(h[0], 63), vld1q_s64(w));
  h[1] = vandq_s64(vshrq_n_s64(h[1], 63), vld1q_s64(w + 2));
  return static_cast<int>(vaddvq_s64(vorrq_s64(h[0], h[1])));
#else
  int r = 0;
  for (int i = 0; i < kLanes; ++i) r |= m[i] < 0 ? 1 << i : 0;
  return r;
#endif
}

JPO_INLINE bool any(M32 m) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  return _mm256_movemask_ps((__m256)m) != 0;
#elif defined(JPO_VECTOR_TYPES) && defined(__SSE2__)
  __m128i h[2];
  std::memcpy(h, &m, sizeof(m));
  return _mm_movemask_epi8(_mm_or_si128(h[0], h[1])) != 0;
#elif defined(JPO_VECTOR_TYPES) && defined(__aarch64__) && defined(__ARM_NEON)
  uint32x4_t h[2];
  std::memcpy(h, &m, sizeof(m));
  return vmaxvq_u32(vorrq_u32(h[0], h[1])) != 0;
#else
  int64_t w[4];
  std::memcpy(w, &m, sizeof(m));
  return (w[0] | w[1] | w[2] | w[3]) != 0;
#endif
}

JPO_INLINE float sum(F32 a) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  const __m256 v = (__m256)a;
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
#elif defined(JPO_VECTOR_TYPES) && defined(__SSE2__)
  __m128 h[2];
  std::memcpy(h, &a, sizeof(a));
  __m128 s = _mm_add_ps(h[0], h[1]);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
#elif defined(JPO_VECTOR_TYPES) && defined(__aarch64__) && defined(__ARM_NEON)
  float32x4_t h[2];
  std::memcpy(h, &a, sizeof(a));
  return vaddvq_f32(vaddq_f32(h[0], h[1]));
#else
  float s = 0.0f;
  for (int i = 0; i < kFloats; ++i) s += a[i];
  return s;
#endif
}

JPO_INLINE int count(M32 m) {
#if defined(JPO_VECTOR_TYPES) && defined(__AVX__)
  static const unsigned char pop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
  const int b = _mm256_movemask_ps((__m256)m);
  return pop4[b & 15] + pop4[b >> 4];
#elif defined(JPO_VECTOR_TYPES) && defined(__aarch64__) && defined(__ARM_NEON)
  int32x4_t h[2];
  std::memcpy(h, &m, sizeof(m));
  return -vaddvq_s32(vaddq_s32(h[0], h[1]));
#else
  int s = 0;
  for (int i = 0; i < kFloats; ++i) s -= m[i];
  return s;
#endif
}

// f(I) for I in [A, B) with I a compile-time constant: the loops of the solvers are short and nested, and
// left to the compiler many of them stay loops, at several times the cost.
template <int A, int B, class Fn>
JPO_INLINE void unroll(Fn&& f) {
  if constexpr (A < B) {
    f(std::integral_constant<int, A>());
    unroll<A + 1, B>(f);
  }
}
#define JPO_EACH(i, A, B) unroll<(A), (B)>([&](auto i) JPO_LAMBDA_INLINE {
#define JPO_END })

}  // namespace
}  // namespace jpo
