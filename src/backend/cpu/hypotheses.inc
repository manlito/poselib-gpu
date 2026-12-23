// The solvers of kernels.inc on four samples at once (F64 lanes) and the scores on eight points at once
// (F32 lanes). The same methods as kernels.inc, with the branches turned into lane masks and the root
// search of the five-point solver done on a grid. The solvers are ported from PoseLib (kernels.inc,
// LICENSE.PoseLib). Included by hypotheses_base.cpp and hypotheses_avx2.cpp, which define
// JPO_HYPOTHESES and JPO_SOLVERS, the names of the tables at the end.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "backend/cpu/hypotheses.h"
#include "backend/cpu/kernels_cpu.h"
#include "backend/cpu/lanes.h"

namespace jpo {
namespace {

const double kBig = 3.0e38;

JPO_INLINE F64 dot3(const F64* a, const F64* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
JPO_INLINE void cross3(const F64* a, const F64* b, F64* c) {
  c[0] = a[1] * b[2] - a[2] * b[1];
  c[1] = a[2] * b[0] - a[0] * b[2];
  c[2] = a[0] * b[1] - a[1] * b[0];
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

// Index of the lowest set bit of a lane set (not 0).
JPO_INLINE int lowest(int m) {
  static const signed char at[16] = {0, 0, 1, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0};
  return at[m];
}
JPO_INLINE M64 lane_mask(int l) {
  M64 m = m64(0);
  m[l] = -1;
  return m;
}

// ---------------------------------------------------------------------------------------------------
// Five-point solver.

// out += (or =) the product of a quadratic q (x2 xy xz x y2 yz y z2 z 1) and a linear form l (x y z 1,
// at stride 9), three such products summed: the coefficients of x3 y3 x2y xy2 x2z x2 y2z y2 xyz xy |
// xz2 xz x yz2 yz y z3 z2 z 1.
JPO_INLINE void product_row(const F64* q0, const F64* q1, const F64* q2, const F64* l0, const F64* l1, const F64* l2,
                            F64* out) {
#define T(m, b) (q0[m] * l0[9 * (b)] + q1[m] * l1[9 * (b)] + q2[m] * l2[9 * (b)])
  out[0] = T(0, 0);
  out[1] = T(4, 1);
  out[2] = T(0, 1) + T(1, 0);
  out[3] = T(1, 1) + T(4, 0);
  out[4] = T(0, 2) + T(2, 0);
  out[5] = T(0, 3) + T(3, 0);
  out[6] = T(4, 2) + T(5, 1);
  out[7] = T(4, 3) + T(6, 1);
  out[8] = T(1, 2) + T(2, 1) + T(5, 0);
  out[9] = T(1, 3) + T(3, 1) + T(6, 0);
  out[10] = T(2, 2) + T(7, 0);
  out[11] = T(2, 3) + T(3, 2) + T(8, 0);
  out[12] = T(3, 3) + T(9, 0);
  out[13] = T(5, 2) + T(7, 1);
  out[14] = T(5, 3) + T(6, 2) + T(8, 1);
  out[15] = T(6, 3) + T(9, 1);
  out[16] = T(7, 2);
  out[17] = T(7, 3) + T(8, 2);
  out[18] = T(8, 3) + T(9, 2);
  out[19] = T(9, 3);
#undef T
}

// q += (sign) u v for linear forms at stride 9.
JPO_INLINE void add_square(const F64* u, const F64* v, F64* q) {
  const F64 u0 = u[0], u1 = u[9], u2 = u[18], u3 = u[27];
  const F64 v0 = v[0], v1 = v[9], v2 = v[18], v3 = v[27];
  q[0] += u0 * v0;
  q[1] += u0 * v1 + u1 * v0;
  q[2] += u0 * v2 + u2 * v0;
  q[3] += u0 * v3 + u3 * v0;
  q[4] += u1 * v1;
  q[5] += u1 * v2 + u2 * v1;
  q[6] += u1 * v3 + u3 * v1;
  q[7] += u2 * v2;
  q[8] += u2 * v3 + u3 * v2;
  q[9] += u3 * v3;
}

// Null space of the epipolar constraints: N[9 v + e], four orthonormal vectors.
static M64 null_space(const F64* b1, const F64* b2, F64* N) {
  F64 V[45];
  const F64 zero = f64(0.0), one = f64(1.0), two = f64(2.0);
  M64 ok = m64(-1);
  JPO_EACH(kc, 0, 5)
    constexpr int k = decltype(kc)::value;
    F64 col[9];
    JPO_EACH(i, 0, 9) col[i] = b2[3 * k + i / 3] * b1[3 * k + i % 3]; JPO_END;
    JPO_EACH(j, 0, k)
      const F64* h = V + 9 * j;
      F64 d[2] = {zero, zero};
      JPO_EACH(i, j, 9) d[i & 1] += h[i] * col[i]; JPO_END;
      const F64 e = (d[0] + d[1]) * two;
      JPO_EACH(i, j, 9) col[i] -= e * h[i]; JPO_END;
    JPO_END;
    F64 tail = zero;
    JPO_EACH(i, k + 1, 9) tail += col[i] * col[i]; JPO_END;
    const F64 n2 = tail + col[k] * col[k];
    ok &= n2 > zero;
    const F64 nrm = vsqrt(n2);
    const F64 head = col[k] + sel(col[k] < zero, -nrm, nrm);
    const F64 vn = one / vsqrt(tail + head * head);
    V[9 * k + k] = head * vn;
    JPO_EACH(i, k + 1, 9) V[9 * k + i] = col[i] * vn; JPO_END;
  JPO_END;
  for (int v = 0; v < 4; ++v) {
    F64 q[9];
    JPO_EACH(i, 0, 9) q[i] = zero; JPO_END;
    q[5 + v] = one;
    JPO_EACH(kc, 0, 5)
      constexpr int k = 4 - decltype(kc)::value;
      const F64* h = V + 9 * k;
      F64 d = h[5] * q[5] + h[6] * q[6], e = h[7] * q[7] + h[8] * q[8];
      JPO_EACH(i, k + 1, 5) e += h[i] * q[i]; JPO_END;
      d = (d + e) * two;
      JPO_EACH(i, k, 9) q[i] -= d * h[i]; JPO_END;
    JPO_END;
    std::memcpy(N + 9 * v, q, sizeof(q));
  }
  return ok;
}

// The ten cubic constraints (rows of 20): 2 E E' E - trace(E E') E = 0 and det(E) = 0.
static void constraints(const F64* N, F64* C) {
  const F64 zero = f64(0.0), half = f64(0.5);
  F64 L[6][10];  // E E' - trace / 2, symmetric: 00 01 02 11 12 22
  static const int at[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      F64* q = L[at[i][j]];
      for (int m = 0; m < 10; ++m) q[m] = zero;
      for (int k = 0; k < 3; ++k) add_square(N + 3 * i + k, N + 3 * j + k, q);
    }
  }
  for (int m = 0; m < 10; ++m) {
    const F64 tr = half * (L[0][m] + L[3][m] + L[5][m]);
    L[0][m] -= tr;
    L[3][m] -= tr;
    L[5][m] -= tr;
  }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      product_row(L[at[i][0]], L[at[i][1]], L[at[i][2]], N + j, N + 3 + j, N + 6 + j, C + 20 * (3 * i + j));
  F64 minor[3][10];
  for (int t = 0; t < 3; ++t) {
    const int c1 = (t + 1) % 3, c2 = (t + 2) % 3;
    F64 neg[10];
    for (int m = 0; m < 10; ++m) minor[t][m] = neg[m] = zero;
    add_square(N + 3 + c1, N + 6 + c2, minor[t]);
    add_square(N + 3 + c2, N + 6 + c1, neg);
    for (int m = 0; m < 10; ++m) minor[t][m] -= neg[m];
  }
  product_row(minor[0], minor[1], minor[2], N, N + 1, N + 2, C + 180);
}

// row[C0 + c] -= sum over j in [J0, J1) of row[j] m[20 j + C0 + c] for c in [0, N): sums of up to six columns
// at a time stay in registers.
template <int J0, int J1, int C0, int N>
JPO_INLINE void subtract_rows(const F64* m, F64* row) {
  if constexpr (N > 0 && J0 < J1) {
    constexpr int K = N < 6 ? N : 6;
    F64 s[K];
    JPO_EACH(c, 0, K) s[c] = row[C0 + c]; JPO_END;
    JPO_EACH(j, J0, J1)
      const F64 f = row[j];
      JPO_EACH(c, 0, K) s[c] -= f * m[20 * j + C0 + c]; JPO_END;
    JPO_END;
    JPO_EACH(c, 0, K) row[C0 + c] = s[c]; JPO_END;
    subtract_rows<J0, J1, C0 + K, N - K>(m, row);
  }
}

// Exchange row k with the row of the largest pivot candidate, in the lanes of `need`.
static void exchange_rows(F64* C, int k, int need) {
  while (need) {
    const int l = lowest(need);
    need &= need - 1;
    int p = k;
    double best = -1.0;
    for (int r = k; r < 10; ++r) {
      const double a = std::fabs(C[20 * r + k][l]);
      if (a > best) best = a, p = r;
    }
    const M64 m = lane_mask(l);
    F64 *u = C + 20 * k, *v = C + 20 * p;
    JPO_EACH(c, 0, 20)
      const F64 a = u[c], b = v[c];
      u[c] = sel(m, b, a);
      v[c] = sel(m, a, b);
    JPO_END;
  }
}

// Solve the left 10x10 block of C away and leave rows 4..9 of the right block (the ones the solver uses)
// in X, 6 x 10. LU by columns and rows in turn. Rows are exchanged only where the pivot is under a
// thousandth of the largest candidate: lanes do not agree on a pivot, exchanging one lane at a time is what
// costs most here, and double has the digits to spare.
static M64 eliminate(F64* C, F64* X) {
  const F64 one = f64(1.0), zero = f64(0.0), least = f64(1.0e-3);
  M64 ok = m64(-1);
  JPO_EACH(kc, 0, 10)
    constexpr int k = decltype(kc)::value;
    // Column k from the diagonal down.
    F64 s[10 - k];
    JPO_EACH(r, 0, 10 - k) s[r] = C[20 * (k + r) + k]; JPO_END;
    JPO_EACH(j, 0, k)
      const F64 u = C[20 * j + k];
      JPO_EACH(r, 0, 10 - k) s[r] -= C[20 * (k + r) + j] * u; JPO_END;
    JPO_END;
    F64 big = zero;
    JPO_EACH(r, 0, 10 - k)
      const F64 a = vabs(s[r]);
      big = sel(a > big, a, big);
      C[20 * (k + r) + k] = s[r];
    JPO_END;
    ok &= big > zero;
    const int need = bits(vabs(s[0]) < least * big);
    if (need) exchange_rows(C, k, need);
    // Row k right of the diagonal.
    F64* row = C + 20 * k;
    subtract_rows<0, k, k + 1, 19 - k>(C, row);
    const F64 inv = one / row[k];
    JPO_EACH(c, k + 1, 20) row[c] *= inv; JPO_END;
  JPO_END;
  JPO_EACH(i, 1, 6)
    constexpr int r = 9 - decltype(i)::value;
    subtract_rows<r + 1, 10, 10, 10>(C, C + 20 * r);
  JPO_END;
  for (int r = 4; r < 10; ++r) std::memcpy(X + 10 * (r - 4), C + 20 * r + 10, 10 * sizeof(F64));
  return ok;
}

// Sign changes of the Sturm sequence at K points per lane, as negative counts. The points are
// independent chains, so K of them cost little more than one.
template <int K>
JPO_INLINE void sign_changes(const F64* sv, const F64* x, M64* cnt) {
  const F64 zero = f64(0.0);
  F64 f1[K], f2[K];
  M64 neg[K];
  for (int k = 0; k < K; ++k) {
    f2[k] = sv[29];
    f1[k] = sv[27] + x[k] * sv[28];
    neg[k] = f1[k] < zero;
    cnt[k] = neg[k] ^ (f2[k] < zero);
  }
  JPO_EACH(ii, 0, 9)
    constexpr int i = 8 - decltype(ii)::value;
    const F64 a = sv[3 * i], b = sv[3 * i + 1], c = sv[3 * i + 2];
    JPO_EACH(k, 0, K)
      const F64 f0 = (a + x[k] * b) * f1[k] + c * f2[k];
      const M64 n = f0 < zero;
      cnt[k] += n ^ neg[k];
      neg[k] = n;
      f2[k] = f1[k];
      f1[k] = f0;
    JPO_END;
  JPO_END;
}

// The real roots of the degree-10 polynomials c[0..10] (constant first): roots[s] for s below
// n_roots[lane]. A root z outside [-1, 1] is searched as 1 / z on the reversed polynomial, so every
// bracket lies in [-1, 1]. Brackets come from the Sturm sequence on a grid that is uniform in atan(z)
// (the null-space basis has no preferred direction, so neither do the roots), and are cut further only
// where a cell holds several roots. Roots beyond 1e5 are dropped.
const int kGrid = 17;
const int kMaxRoots = 12;  // 10, and room for groups of four

template <int K>
static void refine_roots(const F64* fz, const double (*ba)[kLanes], const double (*bb)[kLanes],
                         const int64_t (*outer)[kLanes], F64* roots) {
  const F64 zero = f64(0.0), one = f64(1.0), half = f64(0.5);
  F64 a[K], b[K], x[K], dx[K], tol[K], sign[K], p[K][11];
  M64 out[K], live[K];
  F64 fa[K], fb[K];
  JPO_EACH(k, 0, K)
    std::memcpy(&a[k], ba[k], sizeof(F64));
    std::memcpy(&b[k], bb[k], sizeof(F64));
    std::memcpy(&out[k], outer[k], sizeof(M64));
    JPO_EACH(i, 0, 11) p[k][i] = sel(out[k], fz[10 - i], fz[i]); JPO_END;
    fa[k] = fb[k] = p[k][10];
  JPO_END;
  JPO_EACH(i, 0, 10)
    JPO_EACH(k, 0, K)
      fa[k] = fa[k] * a[k] + p[k][9 - i];
      fb[k] = fb[k] * b[k] + p[k][9 - i];
    JPO_END;
  JPO_END;
  JPO_EACH(k, 0, K)
    sign[k] = sel(fa[k] < zero, -one, one);
    dx[k] = vabs(b[k] - a[k]);
    tol[k] = f64(5.0e-4) * dx[k];
    live[k] = dx[k] > zero;
    const F64 sec = a[k] + (b[k] - a[k]) * (fa[k] / (fa[k] - fb[k]));
    x[k] = sel((sec - a[k]) * (sec - b[k]) < zero, sec, (a[k] + b[k]) * half);
  JPO_END;
  for (int it = 0; it < 48; ++it) {
    F64 f[K], g[K], h[K];
    JPO_EACH(k, 0, K)
      f[k] = p[k][10] * x[k] + p[k][9];
      g[k] = p[k][10];
      h[k] = zero;
    JPO_END;
    JPO_EACH(i, 1, 10)
      JPO_EACH(k, 0, K)
        h[k] = h[k] * x[k] + g[k];
        g[k] = g[k] * x[k] + f[k];
        f[k] = f[k] * x[k] + p[k][9 - i];
      JPO_END;
    JPO_END;
    M64 running = m64(0);
    JPO_EACH(k, 0, K)
      const M64 same = f[k] * sign[k] > zero;  // the root is on b's side
      a[k] = sel(live[k] & same, x[k], a[k]);
      b[k] = sel(live[k] & ~same, x[k], b[k]);
      const F64 gg = g[k] * g[k], fh = f[k] * h[k];
      const F64 step = f[k] * g[k] / (gg - fh);  // tends to 0 where g does: not a sign of convergence
      const F64 nx = x[k] - step;
      const M64 good = ((nx - a[k]) * (nx - b[k]) <= zero) & (vabs(step) <= half * dx[k]) &
                       (gg > vabs(fh));
      const F64 d = sel(good, vabs(step), vabs(b[k] - a[k]) * half);
      x[k] = sel(live[k], sel(good, nx, (a[k] + b[k]) * half), x[k]);
      dx[k] = sel(live[k], d, dx[k]);
      live[k] &= d > tol[k];
      running |= live[k];
    JPO_END;
    if (!bits(running)) break;
  }
  JPO_EACH(k, 0, K) roots[k] = sel(out[k], one / x[k], x[k]); JPO_END;
}

static int real_roots(const F64* c, M64 ok, F64* roots, int* n_roots) {
  const F64 zero = f64(0.0), one = f64(1.0);
  static const double t1 = 0.19891236737965800691, t2 = 0.41421356237309504880, t3 = 0.66817863791929891999;
  static const double grid[kGrid] = {-1e5, -1.0 / t1, -1.0 / t2, -1.0 / t3, -1.0, -t3, -t2, -t1, 0.0,
                                     t1,   t2,        t3,        1.0,       1.0 / t3, 1.0 / t2, 1.0 / t1, 1e5};
  // The cells' ends in their own chart: 1 / z for cells 0..3 and 12..15.
  static const double lo[16] = {-1e-5, -t1, -t2, -t3, -1.0, -t3, -t2, -t1, 0.0, t1, t2, t3, 1.0, t3, t2, t1};
  static const double hi[16] = {-t1, -t2, -t3, -1.0, -t3, -t2, -t1, 0.0, t1, t2, t3, 1.0, t3, t2, t1, 1e-5};

  F64 sv[30];
  F64 fz[11];
  {
    ok &= vabs(c[10]) > zero;
    const F64 ci = one / c[10];
    F64 f[33];
    for (int i = 0; i < 10; ++i) fz[i] = c[i] * ci;
    fz[10] = one;
    for (int i = 0; i < 11; ++i) f[i] = fz[i];
    for (int i = 0; i < 10; ++i) f[11 + i] = fz[i + 1] * f64((i + 1) / 10.0);
    JPO_EACH(ii, 0, 9)
      constexpr int i = decltype(ii)::value;
      constexpr int o1 = 11 * (i % 3), o2 = 11 * ((i + 1) % 3), o3 = 11 * ((i + 2) % 3);
      const F64 l1 = f[o1 + 10 - i], l2 = f[o2 + 9 - i];
      const F64 q1 = l1 * l2;
      const F64 q0 = f[o1 + 9 - i] * l2 - l1 * f[o2 + 8 - i];
      F64 r[9];
      r[0] = f[o1] - q0 * f[o2];
      JPO_EACH(j, 1, 9 - i) r[j] = f[o1 + j] - q1 * f[o2 + j - 1] - q0 * f[o2 + j]; JPO_END;
      const F64 cc = -vabs(r[8 - i]);
      const F64 inv = one / cc;
      JPO_EACH(j, 0, 9 - i) f[o3 + j] = r[j] * inv; JPO_END;
      sv[3 * i] = q0;
      sv[3 * i + 1] = q1;
      sv[3 * i + 2] = cc;
    JPO_END;
    sv[27] = f[0];
    sv[28] = f[1];
    sv[29] = f[11];
  }

  // Brackets, per lane, in the chart of their cell.
  double ba[kMaxRoots][kLanes], bb[kMaxRoots][kLanes];
  int64_t outer[kMaxRoots][kLanes];
  int nb[kLanes] = {0, 0, 0, 0};
  struct Cell {
    double a, b;  // chart coordinates
    int na, nb;   // sign changes there
    bool out;
    int depth;
  };
  Cell stack[kLanes][40];
  int sp[kLanes] = {0, 0, 0, 0};
  {
    M64 cnt[kGrid + 3];
    F64 x[kGrid + 3];
    for (int g = 0; g < kGrid; ++g) x[g] = f64(grid[g]);
    for (int g = kGrid; g < kGrid + 3; ++g) x[g] = f64(0.0);
    for (int g = 0; g < kGrid; g += 4) sign_changes<4>(sv, x + g, cnt + g);
    const int live = bits(ok);
    for (int g = 0; g + 1 < kGrid; ++g) {
      const M64 d = cnt[g + 1] - cnt[g];  // counts are negative: roots in the cell
      int m = bits(m64(0) - d) & live;
      while (m) {
        const int l = lowest(m);
        m &= m - 1;
        const bool out = g < 4 || g >= 12;
        if (d[l] == 1) {
          if (nb[l] < 10) {
            ba[nb[l]][l] = lo[g];
            bb[nb[l]][l] = hi[g];
            outer[nb[l]][l] = out ? -1 : 0;
            nb[l] += 1;
          }
        } else {
          stack[l][sp[l]++] = {lo[g], hi[g], static_cast<int>(-cnt[g][l]), static_cast<int>(-cnt[g + 1][l]), out, 0};
        }
      }
    }
  }
  while (sp[0] | sp[1] | sp[2] | sp[3]) {
    Cell cell[kLanes];
    F64 x[3] = {f64(0.0), f64(0.0), f64(0.0)};
    for (int l = 0; l < kLanes; ++l) {
      cell[l] = sp[l] ? stack[l][--sp[l]] : Cell{0.0, 1.0, 0, 0, false, -1};
      for (int k = 0; k < 3; ++k) {
        const double t = cell[l].a + (cell[l].b - cell[l].a) * (0.25 * (k + 1));
        x[k][l] = cell[l].out ? 1.0 / t : t;
      }
    }
    M64 cnt[3];
    sign_changes<3>(sv, x, cnt);
    for (int l = 0; l < kLanes; ++l) {
      const Cell& q = cell[l];
      if (q.depth < 0) continue;
      const int n[5] = {q.na, static_cast<int>(-cnt[0][l]), static_cast<int>(-cnt[1][l]), static_cast<int>(-cnt[2][l]),
                        q.nb};
      for (int k = 0; k < 4; ++k) {
        const int d = n[k] - n[k + 1];
        if (d <= 0) continue;
        const double a = q.a + (q.b - q.a) * (0.25 * k), b = k == 3 ? q.b : q.a + (q.b - q.a) * (0.25 * (k + 1));
        if (d == 1 || q.depth >= 12) {  // roots closer than 1e-8: one of them
          if (nb[l] < 10) {
            ba[nb[l]][l] = a;
            bb[nb[l]][l] = b;
            outer[nb[l]][l] = q.out ? -1 : 0;
            nb[l] += 1;
          }
        } else if (sp[l] < 40) {
          stack[l][sp[l]++] = {a, b, n[k], n[k + 1], q.out, q.depth + 1};
        }
      }
    }
  }

  int most = 0;
  for (int l = 0; l < kLanes; ++l) most = std::max(most, nb[l]);
  for (int s = 0; s < kMaxRoots; ++s)
    for (int l = 0; l < kLanes; ++l)
      if (s >= nb[l]) ba[s][l] = bb[s][l] = 0.0, outer[s][l] = 0;

  // Halley's method kept inside the bracket (bisection where it leaves or slows down) from the secant
  // point, up to four brackets per lane at a time: one evaluation is a chain of ten dependent steps, so
  // four cost little more than one. It converges with the cube of the step and stops at steps under 5e-4 of
  // the bracket.
  for (int s0 = 0; s0 < most;) {
    const int left = most - s0;
    if (left >= 3) {
      refine_roots<4>(fz, ba + s0, bb + s0, outer + s0, roots + s0);
      s0 += 4;
    } else {
      refine_roots<2>(fz, ba + s0, bb + s0, outer + s0, roots + s0);
      s0 += 2;
    }
  }
  for (int l = 0; l < kLanes; ++l) n_roots[l] = nb[l];
  return most;
}

struct FivePoint {
  F64 N[36];
  F64 P[12], Q[12], R[15];
  F64 roots[kMaxRoots];
  int n_roots[kLanes];
  int most = 0;  // the largest n_roots
};

static void five_point_roots(const F64* b1, const F64* b2, FivePoint* fp) {
  F64 C[200], X[60];
  M64 ok = null_space(b1, b2, fp->N);
  constraints(fp->N, C);
  ok &= eliminate(C, X);
  F64 *P = fp->P, *Q = fp->Q, *R = fp->R;
  for (int i = 0; i < 3; ++i) {
    const F64* ra = X + 20 * i;
    const F64* rb = ra + 10;
    P[4 * i + 0] = ra[2];
    P[4 * i + 1] = ra[1] - rb[2];
    P[4 * i + 2] = ra[0] - rb[1];
    P[4 * i + 3] = -rb[0];
    Q[4 * i + 0] = ra[5];
    Q[4 * i + 1] = ra[4] - rb[5];
    Q[4 * i + 2] = ra[3] - rb[4];
    Q[4 * i + 3] = -rb[3];
    R[5 * i + 0] = ra[9];
    R[5 * i + 1] = ra[8] - rb[9];
    R[5 * i + 2] = ra[7] - rb[8];
    R[5 * i + 3] = ra[6] - rb[7];
    R[5 * i + 4] = -rb[6];
  }
  F64 c[11];
  for (int i = 0; i < 11; ++i) c[i] = f64(0.0);
  for (int t = 0; t < 3; ++t) {
    const int j = (t + 1) % 3, k = (t + 2) % 3;
    F64 mnr[8];
    const F64 *qj = Q + 4 * j, *qk = Q + 4 * k, *rj = R + 5 * j, *rk = R + 5 * k, *pt = P + 4 * t;
    JPO_EACH(dc, 0, 8)
      constexpr int d = decltype(dc)::value;
      F64 s = f64(0.0);
      JPO_EACH(a, d > 4 ? d - 4 : 0, d < 3 ? d + 1 : 4) s += qj[a] * rk[d - a] - qk[a] * rj[d - a]; JPO_END;
      mnr[d] = s;
    JPO_END;
    JPO_EACH(ec, 0, 11)
      constexpr int e = decltype(ec)::value;
      F64 s = c[e];
      JPO_EACH(a, e > 7 ? e - 7 : 0, e < 3 ? e + 1 : 4) s += pt[a] * mnr[e - a]; JPO_END;
      c[e] = s;
    JPO_END;
  }
  fp->most = real_roots(c, ok, fp->roots, fp->n_roots);
}

// The essential matrix of root s in every lane (unit norm up to sqrt 2, as kernels.inc); the mask says where there is one.
static M64 five_point_solution(const FivePoint& fp, int s, F64* E) {
  const F64 one = f64(1.0), zero = f64(0.0);
  const F64 *P = fp.P, *Q = fp.Q, *R = fp.R;
  M64 ok;
  for (int l = 0; l < kLanes; ++l) ok[l] = s < fp.n_roots[l] ? -1 : 0;
  const F64 z = sel(ok, fp.roots[s], zero);
  F64 bx[3], by[3], bb[3];
  for (int i = 0; i < 3; ++i) {
    bx[i] = ((P[4 * i + 3] * z + P[4 * i + 2]) * z + P[4 * i + 1]) * z + P[4 * i + 0];
    by[i] = ((Q[4 * i + 3] * z + Q[4 * i + 2]) * z + Q[4 * i + 1]) * z + Q[4 * i + 0];
    bb[i] = (((R[5 * i + 4] * z + R[5 * i + 3]) * z + R[5 * i + 2]) * z + R[5 * i + 1]) * z + R[5 * i + 0];
  }
  // Two of the three rows: the pair with the largest determinant.
  F64 det = bx[0] * by[1] - bx[1] * by[0];
  F64 nx = bb[1] * by[0] - bb[0] * by[1];
  F64 ny = bx[1] * bb[0] - bx[0] * bb[1];
  for (int i = 0; i < 2; ++i) {
    const F64 d = bx[i] * by[2] - bx[2] * by[i];
    const M64 m = vabs(d) > vabs(det);
    det = sel(m, d, det);
    nx = sel(m, bb[2] * by[i] - bb[i] * by[2], nx);
    ny = sel(m, bx[2] * bb[i] - bx[i] * bb[2], ny);
  }
  ok &= vabs(det) > zero;
  const F64 di = one / det;
  // kernels.inc polishes x, y, z here; in double the roots are exact enough without (1e-6 on E).
  const F64 x = nx * di, y = ny * di;
  const F64 n2 = x * x + y * y + z * z + one;
  ok &= n2 < f64(kBig);
  const F64 inv = one / vsqrt(n2);
  const F64* N = fp.N;
  for (int i = 0; i < 9; ++i) E[i] = (N[i] * x + N[9 + i] * y + N[18 + i] * z + N[27 + i]) * inv;
  return ok;
}

// The frames of an essential matrix of unit norm (kernels.inc, jpo_essential_poses): W and V, orthonormal
// columns, such that the two rotations are R = sg (w0 v0' + w1 v1') + w2 v2' for
// sg = 1, -1 and the translation is w2 up to its sign. Both singular values are sqrt(1/2), so v0 and v1
// need no normalization.
struct Frames {
  F64 w0[3], w1[3], w2[3], v0[3], v1[3], v2[3];
};

static void essential_frames(const F64* E, Frames* f) {
  const F64 one = f64(1.0), root2 = f64(1.4142135623730950488);
  const F64 c0[3] = {E[0], E[3], E[6]}, c1[3] = {E[1], E[4], E[7]}, c2[3] = {E[2], E[5], E[8]};
  F64 u12[3], u13[3], u23[3];
  cross3(c0, c1, u12);
  cross3(c0, c2, u13);
  cross3(c1, c2, u23);
  const F64 n12 = dot3(u12, u12), n13 = dot3(u13, u13), n23 = dot3(u23, u23);
  const M64 use13 = n13 >= n12;
  const F64 na = sel(use13, n13, n12);
  const M64 use23 = n23 >= na;
  const F64 i2 = one / vsqrt(sel(use23, n23, na));
  const F64 i1 = one / vsqrt(sel(use23, dot3(c1, c1), dot3(c0, c0)));
  for (int i = 0; i < 3; ++i) {
    f->w1[i] = sel(use23, c1[i], c0[i]) * i1;
    f->w2[i] = sel(use23, u23[i], sel(use13, u13[i], u12[i])) * i2;
  }
  cross3(f->w1, f->w2, f->w0);
  for (int c = 0; c < 3; ++c) {
    f->v0[c] = root2 * (f->w1[0] * E[c] + f->w1[1] * E[3 + c] + f->w1[2] * E[6 + c]);
    f->v1[c] = -root2 * (f->w0[0] * E[c] + f->w0[1] * E[3 + c] + f->w0[2] * E[6 + c]);
  }
  cross3(f->v0, f->v1, f->v2);
}

// Which lanes see the five sample points in front of both cameras (jpo_cheirality) with each of the four
// motions: plus[k], minus[k] for rotation k with +w2 and -w2. In the frames V and W the rotations are
// diag(sg, sg, 1) and the translation is the third axis, so the four tests share nearly everything.
JPO_INLINE void in_front(const Frames& f, const F64* b1, const F64* b2, M64 ok, M64* plus, M64* minus) {
  const F64 md0 = f64(0.01);
  plus[0] = plus[1] = minus[0] = minus[1] = ok;
  for (int k = 0; k < 5; ++k) {
    const F64* p = b1 + 3 * k;
    const F64* q = b2 + 3 * k;
    const F64 p2 = dot3(f.v2, p), q2 = dot3(f.w2, q);
    const F64 flat = dot3(f.v0, p) * dot3(f.w0, q) + dot3(f.v1, p) * dot3(f.w1, q);
    const F64 up = p2 * q2;
    for (int r = 0; r < 2; ++r) {
      const F64 a = r == 0 ? flat + up : up - flat;  // cosine of the angle between the rays
      const F64 l1 = a * q2 - p2;
      const F64 l2 = q2 - a * p2;
      const F64 md = md0 - md0 * a * a;
      plus[r] &= (l1 > md) & (l2 > md);
      minus[r] &= (-l1 > md) & (-l2 > md);
    }
  }
}

// ---------------------------------------------------------------------------------------------------
// P3P.

// One real root of x^3 + c2 x^2 + c1 x + c0, the largest where there are three; the mask says where it
// is the only one. Newton's method from outside the root.
static F64 cubic_root(F64 c2, F64 c1, F64 c0, M64* single) {
  const F64 zero = f64(0.0), third = f64(1.0 / 3.0);
  const F64 shift = c2 * third;
  const F64 a = c1 - c2 * shift;
  const F64 b = (f64(2.0) * c2 * c2 * c2 - f64(9.0) * c2 * c1) * f64(1.0 / 27.0) + c0;
  const F64 disc = b * b * f64(0.25) + a * a * a * f64(1.0 / 27.0);
  *single = disc > zero;
  // t^3 + a t - |b| = 0 has its largest root at a t >= 0, mirrored back when the single root is negative.
  const M64 flip = *single & (b > zero);
  const F64 bs = sel(flip, -b, b);
  // Start: 2 sqrt(-a / 3) bounds the largest of three roots; for a single one, a cube root of |b| from
  // the exponent bits (float is enough) plus that.
  F64 start = vsqrt(sel(a < zero, f64(-4.0 / 3.0) * a, zero));
  F64 cb;
  for (int l = 0; l < kLanes; ++l) {
    float v = static_cast<float>(bs[l] < 0 ? -bs[l] : bs[l]);
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u = u / 3 + 709921077u;
    std::memcpy(&v, &u, 4);
    cb[l] = v;
  }
  F64 t = sel(*single, sel(cb > start, cb, start), start);
  for (int it = 0; it < 20; ++it) {
    const F64 tt = t * t;
    const F64 f = (tt + a) * t + bs;
    const F64 g = f64(3.0) * tt + a;
    const F64 step = sel(vabs(g) > zero, f / g, zero);
    t -= step;
    if (bits(vabs(step) > f64(1e-9) * (f64(1e-3) + vabs(t))) == 0) break;
  }
  return sel(flip, -t, t) - shift;
}

struct ThreePoint {
  F64 pose[4][12];
  M64 ok[4];
};

JPO_INLINE void swap_if(M64 m, F64& a, F64& b) {
  const F64 t = sel(m, b, a);
  b = sel(m, a, b);
  a = t;
}

static void p3p(const F64* xin, const F64* Xin, ThreePoint* out) {
  const F64 zero = f64(0.0), one = f64(1.0), two = f64(2.0), half = f64(0.5), big = f64(kBig);
  F64 x[9], X[9];
  for (int i = 0; i < 9; ++i) x[i] = xin[i], X[i] = Xin[i];
  F64 X01[3], X02[3], X12[3];
  for (int i = 0; i < 3; ++i) {
    X01[i] = X[i] - X[3 + i];
    X02[i] = X[i] - X[6 + i];
    X12[i] = X[3 + i] - X[6 + i];
  }
  F64 a01 = dot3(X01, X01), a02 = dot3(X02, X02), a12 = dot3(X12, X12);
  // Reorder so that the largest distance is between points 1 and 2.
  const M64 s02 = (a01 > a02) & (a01 > a12);     // exchange points 0 and 2
  const M64 s01 = ~(a01 > a02) & (a02 > a12);    // exchange points 0 and 1
  for (int i = 0; i < 3; ++i) {
    swap_if(s02, x[i], x[6 + i]);
    swap_if(s02, X[i], X[6 + i]);
    swap_if(s01, x[i], x[3 + i]);
    swap_if(s01, X[i], X[3 + i]);
    X01[i] = X[i] - X[3 + i];
    X02[i] = X[i] - X[6 + i];
  }
  swap_if(s02, a01, a12);
  swap_if(s01, a02, a12);
  M64 ok = a12 > zero;

  const F64 a12d = one / a12;
  const F64 a = a01 * a12d, b = a02 * a12d;
  const F64 m01 = dot3(x, x + 3), m02 = dot3(x, x + 6), m12 = dot3(x + 3, x + 6);
  const F64 m12sq = one - m12 * m12, m02sq = m02 * m02 - one, m01sq = m01 * m01 - one;
  const F64 m013 = two * m01 * m02 * m12 - two;
  const F64 bsqm12sq = b * b * m12sq, asqm12sq = a * a * m12sq, abm12sq = two * a * b * m12sq;
  const F64 k3 = one / (bsqm12sq + b * m02sq);
  const F64 k2 = k3 * ((a - one) * m02sq + abm12sq + bsqm12sq + b * m013);
  const F64 k1 = k3 * (asqm12sq + abm12sq + a * m013 + (b - one) * m01sq);
  const F64 k0 = k3 * (asqm12sq + a * m01sq);
  ok &= (vabs(k2) < big) & (vabs(k1) < big) & (vabs(k0) < big);
  M64 single;
  const F64 s = cubic_root(k2, k1, k0, &single);

  // The degenerate conic, symmetric: c00 c01 c02 c11 c12 c22, factored into two lines p.
  const F64 c00 = s * (one - b) - a, c01 = -m02 * s, c02 = a * m12 + b * m12 * s, c11 = s + one, c12 = -m01,
            c22 = one - a - b * s;
  const F64 j00 = c12 * c12 - c11 * c22, j01 = c01 * c22 - c02 * c12, j02 = c02 * c11 - c01 * c12;
  const F64 j11 = c02 * c02 - c00 * c22, j12 = c00 * c12 - c01 * c02, j22 = c01 * c01 - c00 * c11;
  const M64 first = (j00 > j11) & (j00 > j22);
  const M64 second = ~(j00 > j11) & (j11 > j22);
  const F64 dd = sel(first, j00, sel(second, j11, j22));
  ok &= dd > zero;
  const F64 di = one / vsqrt(dd);
  const F64 v0 = sel(first, j00, sel(second, j01, j02)) * di;
  const F64 v1 = sel(first, j01, sel(second, j11, j12)) * di;
  const F64 v2 = sel(first, j02, sel(second, j12, j22)) * di;
  (void)v0;
  const F64 line[2][3] = {{c00, c01 + v2, c02 - v1}, {c00, c01 - v2, c02 + v1}};

  // XX = inverse of [X01 X02 X01 x X02] (columns): its rows are X02 x n, n x X01 and n over |n|^2.
  F64 nn[3], XX[9];
  cross3(X01, X02, nn);
  const F64 n2 = dot3(nn, nn);
  ok &= n2 > zero;
  const F64 id = one / n2;
  cross3(X02, nn, XX);
  cross3(nn, X01, XX + 3);
  for (int i = 0; i < 3; ++i) {
    XX[i] *= id;
    XX[3 + i] *= id;
    XX[6 + i] = nn[i] * id;
  }

  for (int k = 0; k < 4; ++k) out->ok[k] = m64(0);
  for (int i = 0; i < 2; ++i) {
    if (i == 1) ok &= ~(single & (out->ok[0] | out->ok[1]));
    if (bits(ok) == 0) return;
    const F64 p0 = line[i][0], p1 = line[i][1], p2 = line[i][2];
    const M64 sw = vabs(p0) <= vabs(p1);
    const F64 pi = -one / sel(sw, p1, p0);
    const F64 w0 = sel(sw, p0, p1) * pi, w1 = p2 * pi;
    const F64 ca = one / sel(sw, w1 * w1 - b, one - a - a * w1 * w1 + two * a * m12 * w1);
    const F64 cb = two * ca * sel(sw, b * m12 - m02 * w1 + w0 * w1, a * m12 * w0 - m01 - a * w0 * w1);
    const F64 cc = ca * sel(sw, w0 * w0 - two * m02 * w0 - b + one, one - a * w0 * w0);
    const F64 disc = cb * cb - f64(4.0) * cc;
    const M64 real = disc >= f64(-1.0e-12);
    const M64 pos = disc >= zero;
    const F64 y = vsqrt(sel(pos, disc, zero));
    const M64 neg = cb < zero;
    const F64 q = sel(neg, half * (y - cb), -half * (y + cb));  // the root of larger magnitude
    const F64 other = cc / q;
    const F64 tau2[2] = {q, sel(pos, other, f64(-1.0))};
    for (int ti = 0; ti < 2; ++ti) {
      const F64 tau = tau2[ti];
      M64 good = ok & real & (tau > zero);
      if (bits(good) == 0) continue;
      const F64 mm = sel(sw, m12, m01), aa = sel(sw, a12, a01);
      const F64 dm = vsqrt(aa / (tau * (tau - two * mm) + one));
      const F64 dn = tau * dm;
      const F64 dl = w0 * dm + w1 * dn;
      good &= dl >= zero;
      if (bits(good) == 0) continue;
      F64 d0 = sel(sw, dl, dm), d1 = dn, d2 = sel(sw, dm, dl);
      for (int it = 0; it < 5; ++it) {  // Newton on the three distance equations
        const F64 r1 = d0 * d0 - two * d0 * d1 * m01 + d1 * d1 - a01;
        const F64 r2 = d0 * d0 - two * d0 * d2 * m02 + d2 * d2 - a02;
        const F64 r3 = d1 * d1 - two * d1 * d2 * m12 + d2 * d2 - a12;
        const M64 go = good & (vabs(r1) + vabs(r2) + vabs(r3) > f64(1.0e-10));
        if (bits(go) == 0) break;
        const F64 x11 = d0 - d1 * m01, x12 = d1 - d0 * m01, x21 = d0 - d2 * m02, x23 = d2 - d0 * m02;
        const F64 x32 = d1 - d2 * m12, x33 = d2 - d1 * m12;
        const F64 den = x11 * x23 * x32 + x12 * x21 * x33;
        const F64 dj = sel(go & (vabs(den) > zero), half / den, zero);
        d0 += (x12 * x23 * r3 - x23 * x32 * r1 - x12 * x33 * r2) * dj;
        d1 += (x11 * x33 * r2 - x21 * x33 * r1 - x11 * x23 * r3) * dj;
        d2 += (x21 * x32 * r1 - x11 * x32 * r2 - x12 * x21 * r3) * dj;
      }
      F64 a1[3], a2[3], a3[3];
      for (int k = 0; k < 3; ++k) {
        a1[k] = d0 * x[k] - d1 * x[3 + k];
        a2[k] = d0 * x[k] - d2 * x[6 + k];
      }
      cross3(a1, a2, a3);
      F64* P = out->pose[2 * i + ti];
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) P[3 * r + c] = a1[r] * XX[c] + a2[r] * XX[3 + c] + a3[r] * XX[6 + c];
        P[9 + r] = d0 * x[r] - dot3(P + 3 * r, X);
        good &= vabs(P[9 + r]) < big;
      }
      out->ok[2 * i + ti] = good;
    }
  }
}

// ---------------------------------------------------------------------------------------------------
// Scores (kernels.inc, "Scores"), in blocks of 16 points. Float: they only rank the hypotheses, and
// core/estimator.cpp scores the winner again in double.

// Every block is 16 stored points: the start is a multiple of 16 and the last, partial block reads the
// last 16 points and masks those that belong to the block before. It is kept out of the first pre_k.

const uint32_t kBlock = 16;

// Points shorter than a block, copied; the rest is NaN, which counts as an outlier.
static void copy_short(const float* const* col, int n_col, uint32_t first, uint32_t n, float (*tmp)[kBlock],
                       const float** at) {
  for (int c = 0; c < n_col; ++c) {
    for (uint32_t j = 0; j < kBlock; ++j) tmp[c][j] = j < n ? col[c][first + j] : NAN;
    at[c] = tmp[c];
  }
}

// block(at, j, mask, &gain): points j .. j + 7 of the columns at `at`; adds what the inliers fall short of
// one each to gain and returns their mask.
template <int NCol, class Block>
JPO_INLINE float score_points(const CpuPoints& pts, const RoundItem& it, uint32_t start, float bound, Block block) {
  static const int32_t tail_mask[2 * kBlock] = {0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  0,
                                                -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  const uint32_t n = it.n;
  const uint32_t whole = n / kBlock * kBlock;
  float score = 0.0f;
  uint32_t inliers = 0;
  uint32_t p0 = start;
  const float* base[NCol];
  float tmp[NCol][kBlock];
  if (n < kBlock)
    copy_short(pts.col, NCol, it.first, n, tmp, base);
  else
    for (int c = 0; c < NCol; ++c) base[c] = pts.col[c] + it.first;
  for (uint32_t i = 0; i < n; i += kBlock) {
    F32 gain = f32(0.0f);
    M32 a, b;
    uint32_t cnt = kBlock;
    if (p0 < whole || n < kBlock) {
      if (n < kBlock) cnt = n;
      a = block(base, p0, &gain, nullptr);
      b = block(base, p0 + kFloats, &gain, nullptr);
    } else {
      cnt = n - whole;
      M32 m[2];
      std::memcpy(m, tail_mask + cnt, sizeof(m));
      a = block(base, n - kBlock, &gain, &m[0]);
      b = block(base, n - kBlock + kFloats, &gain, &m[1]);
    }
    score += static_cast<float>(cnt);
    if (any(a | b)) {
      inliers += static_cast<uint32_t>(count(a) + count(b));
      score -= sum(gain);
    }
    if (score > bound) return score;
    if (i + kBlock == it.pre_k && inliers < it.pre_min) return static_cast<float>(kNoScore);
    p0 += kBlock;
    if (p0 >= n) p0 = 0;
  }
  return score;
}

static float score_relative(const CpuPoints& pts, const RoundItem& it, const double* P, const double* E,
                            uint32_t start, float bound) {
  F32 e[9], r[9], tt[3];
  for (int i = 0; i < 9; ++i) e[i] = f32(static_cast<float>(E[i])), r[i] = f32(static_cast<float>(P[i]));
  for (int i = 0; i < 3; ++i) tt[i] = f32(static_cast<float>(P[9 + i]));
  const F32 sq_thr = f32(static_cast<float>(1.0 / it.inv_sq_thr));
  const F32 one = f32(1.0f), md0 = f32(0.01f);
  return score_points<6>(pts, it, start, bound, [&](const float* const* at, uint32_t j, F32* gain, const M32* mask) JPO_LAMBDA_INLINE -> M32 {
    const F32 x1 = loadf(at[0] + j), y1 = loadf(at[1] + j), x2 = loadf(at[2] + j), y2 = loadf(at[3] + j);
    const F32 a0 = e[0] * x1 + e[1] * y1 + e[2];
    const F32 a1 = e[3] * x1 + e[4] * y1 + e[5];
    const F32 a2 = e[6] * x1 + e[7] * y1 + e[8];
    const F32 b0 = e[0] * x2 + e[3] * y2 + e[6];
    const F32 b1 = e[1] * x2 + e[4] * y2 + e[7];
    const F32 c = x2 * a0 + y2 * a1 + a2;
    const F32 c2 = c * c;
    const F32 den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
    M32 in = c2 < den;
    if (mask) in = in & *mask;
    if (!any(in)) return in;
    // jpo_cheirality with the lengths of the rays factored out.
    const F32 i1 = loadf(at[4] + j), i2 = loadf(at[5] + j);
    const F32 r0 = r[0] * x1 + r[1] * y1 + r[2];
    const F32 r1 = r[3] * x1 + r[4] * y1 + r[5];
    const F32 r2 = r[6] * x1 + r[7] * y1 + r[8];
    const F32 a = -(r0 * x2 + r1 * y2 + r2) * i1 * i2;
    const F32 bb1 = -(r0 * tt[0] + r1 * tt[1] + r2 * tt[2]) * i1;
    const F32 bb2 = (x2 * tt[0] + y2 * tt[1] + tt[2]) * i2;
    const F32 md = md0 * (one - a * a);
    in = in & (bb1 - a * bb2 > md) & (bb2 - a * bb1 > md);
    *gain += sel(in, one - c2 / den, f32(0.0f));
    return in;
  });
}

static float score_absolute(const CpuPoints& pts, const RoundItem& it, const double* P, uint32_t start, float bound) {
  F32 p[12];
  for (int i = 0; i < 12; ++i) p[i] = f32(static_cast<float>(P[i]));
  const F32 sq_thr = f32(static_cast<float>(1.0 / it.inv_sq_thr));
  const F32 one = f32(1.0f), zero = f32(0.0f);
  return score_points<5>(pts, it, start, bound, [&](const float* const* at, uint32_t j, F32* gain, const M32* mask) JPO_LAMBDA_INLINE -> M32 {
    const F32 X = loadf(at[2] + j), Y = loadf(at[3] + j), Z = loadf(at[4] + j);
    const F32 z0 = p[0] * X + p[1] * Y + p[2] * Z + p[9];
    const F32 z1 = p[3] * X + p[4] * Y + p[5] * Z + p[10];
    const F32 z2 = p[6] * X + p[7] * Y + p[8] * Z + p[11];
    const F32 d0 = z0 - z2 * loadf(at[0] + j);
    const F32 d1 = z1 - z2 * loadf(at[1] + j);
    const F32 num = d0 * d0 + d1 * d1;
    const F32 den = z2 * z2 * sq_thr;
    M32 in = (z2 > zero) & (num < den);
    if (mask) in = in & *mask;
    if (!any(in)) return in;
    *gain += sel(in, one - num / den, zero);
    return in;
  });
}

// ---------------------------------------------------------------------------------------------------
// Runs of hypotheses.

// A multiple of 16 that leaves pre_k whole points after it.
inline uint32_t scoring_start(uint32_t seed, const RoundItem& it, uint32_t iter) {
  const uint32_t blocks = it.n / kBlock, pre = it.pre_k / kBlock;
  if (blocks <= pre) return 0;
  return kd::jpo_hash(kd::jpo_sample_base(seed, it.problem, iter & ~31u) ^ 0x5bd1e995u) % (blocks - pre + 1) * kBlock %
         (blocks * kBlock);
}

inline float float_bound(const RoundItem& it, const CpuBest& best) {
  const double b = std::min(best.score, it.bound);
  return b >= kNoScore ? static_cast<float>(kNoScore) : static_cast<float>(b);
}

inline void consider(float score, uint32_t iter, const double* model, CpuBest* best) {
  if (!(score < best->score || (score == best->score && best->found && iter < best->iter))) return;
  best->score = score;
  best->iter = iter;
  best->found = true;
  std::memcpy(best->model, model, sizeof(best->model));
}

static void relative_run(const CpuPoints& p, const RoundItem& it, uint32_t seed, uint32_t iter0, uint32_t count,
                         CpuBest* best) {
  const double* pts = p.pts + 4 * static_cast<size_t>(it.first);
  for (uint32_t h = 0; h < count; h += kLanes) {
    const int used = static_cast<int>(std::min<uint32_t>(kLanes, count - h));
    F64 b1[15], b2[15];
    for (int l = 0; l < kLanes; ++l) {
      uint32_t idx[5];
      const uint32_t iter = iter0 + h + static_cast<uint32_t>(l < used ? l : 0);
      kd::jpo_sample(kd::jpo_sample_base(seed, it.problem, iter), it.n, 5, idx);
      for (int k = 0; k < 5; ++k) {
        const double* q = pts + 4 * static_cast<size_t>(idx[k]);
        b1[3 * k][l] = q[0];
        b1[3 * k + 1][l] = q[1];
        b2[3 * k][l] = q[2];
        b2[3 * k + 1][l] = q[3];
      }
    }
    for (int k = 0; k < 5; ++k) {
      for (F64* b : {b1 + 3 * k, b2 + 3 * k}) {
        const F64 i = f64(1.0) / vsqrt(b[0] * b[0] + b[1] * b[1] + f64(1.0));
        b[0] *= i;
        b[1] *= i;
        b[2] = i;
      }
    }
    FivePoint fp;
    five_point_roots(b1, b2, &fp);
    for (int s = 0; s < fp.most; ++s) {
      F64 E[9];
      Frames f;
      M64 plus[2], minus[2];
      const M64 ok = five_point_solution(fp, s, E);
      essential_frames(E, &f);
      in_front(f, b1, b2, ok, plus, minus);
      for (int k = 0; k < 2; ++k) {
        const int mp = bits(plus[k]);
        int m = (mp | bits(minus[k])) & ((1 << used) - 1);
        while (m) {
          const int l = lowest(m);
          m &= m - 1;
          const double st = (mp >> l) & 1 ? 1.0 : -1.0;
          const double sg = k == 0 ? 1.0 : -1.0;
          double model[12], El[9];
          for (int r = 0; r < 3; ++r) {
            const double a0 = sg * f.w0[r][l], a1 = sg * f.w1[r][l], a2 = f.w2[r][l];
            for (int c = 0; c < 3; ++c) model[3 * r + c] = a0 * f.v0[c][l] + a1 * f.v1[c][l] + a2 * f.v2[c][l];
            model[9 + r] = st * a2;
          }
          for (int i = 0; i < 9; ++i) El[i] = E[i][l];
          const uint32_t iter = iter0 + h + static_cast<uint32_t>(l);
          consider(score_relative(p, it, model, El, scoring_start(seed, it, iter), float_bound(it, *best)), iter, model,
                   best);
        }
      }
    }
  }
}

static void absolute_run(const CpuPoints& p, const RoundItem& it, uint32_t seed, uint32_t iter0, uint32_t count,
                         CpuBest* best) {
  const double* pts = p.pts + 5 * static_cast<size_t>(it.first);
  for (uint32_t h = 0; h < count; h += kLanes) {
    const int used = static_cast<int>(std::min<uint32_t>(kLanes, count - h));
    F64 xs[9], Xs[9];
    for (int l = 0; l < kLanes; ++l) {
      uint32_t idx[5];
      const uint32_t iter = iter0 + h + static_cast<uint32_t>(l < used ? l : 0);
      kd::jpo_sample(kd::jpo_sample_base(seed, it.problem, iter), it.n, 3, idx);
      for (int k = 0; k < 3; ++k) {
        const double* q = pts + 5 * static_cast<size_t>(idx[k]);
        xs[3 * k][l] = q[0];
        xs[3 * k + 1][l] = q[1];
        for (int d = 0; d < 3; ++d) Xs[3 * k + d][l] = q[2 + d];
      }
    }
    for (int k = 0; k < 3; ++k) {
      F64* b = xs + 3 * k;
      const F64 i = f64(1.0) / vsqrt(b[0] * b[0] + b[1] * b[1] + f64(1.0));
      b[0] *= i;
      b[1] *= i;
      b[2] = i;
    }
    ThreePoint tp;
    p3p(xs, Xs, &tp);
    for (int s = 0; s < 4; ++s) {
      int m = bits(tp.ok[s]) & ((1 << used) - 1);
      while (m) {
        const int l = lowest(m);
        m &= m - 1;
        double Pl[12];
        for (int i = 0; i < 12; ++i) Pl[i] = tp.pose[s][i][l];
        const uint32_t iter = iter0 + h + static_cast<uint32_t>(l);
        consider(score_absolute(p, it, Pl, scoring_start(seed, it, iter), float_bound(it, *best)), iter, Pl, best);
      }
    }
  }
}

// The solvers alone, for the tests.
static void solve_relpose_5pt(const double* b1, const double* b2, int n, double* E, int* n_solutions) {
  F64 v1[15], v2[15];
  for (int l = 0; l < kLanes; ++l)
    for (int i = 0; i < 15; ++i) v1[i][l] = b1[15 * (l < n ? l : 0) + i], v2[i][l] = b2[15 * (l < n ? l : 0) + i];
  FivePoint fp;
  five_point_roots(v1, v2, &fp);
  for (int l = 0; l < n; ++l) n_solutions[l] = 0;
  for (int s = 0; s < fp.most; ++s) {
    F64 Es[9];
    const int m = bits(five_point_solution(fp, s, Es));
    for (int l = 0; l < n; ++l)
      if ((m >> l) & 1) {
        for (int i = 0; i < 9; ++i) E[90 * l + 9 * n_solutions[l] + i] = Es[i][l];
        n_solutions[l] += 1;
      }
  }
}

static void solve_p3p(const double* xs, const double* Xs, int n, double* P, int* n_solutions) {
  F64 v[9], V[9];
  for (int l = 0; l < kLanes; ++l)
    for (int i = 0; i < 9; ++i) v[i][l] = xs[9 * (l < n ? l : 0) + i], V[i][l] = Xs[9 * (l < n ? l : 0) + i];
  ThreePoint tp;
  p3p(v, V, &tp);
  for (int l = 0; l < n; ++l) n_solutions[l] = 0;
  for (int s = 0; s < 4; ++s) {
    const int m = bits(tp.ok[s]);
    for (int l = 0; l < n; ++l)
      if ((m >> l) & 1) {
        for (int i = 0; i < 12; ++i) P[48 * l + 12 * n_solutions[l] + i] = tp.pose[s][i][l];
        n_solutions[l] += 1;
      }
  }
}

}  // namespace

extern const CpuHypotheses JPO_HYPOTHESES = {relative_run, absolute_run};
extern const CpuSolvers JPO_SOLVERS = {solve_relpose_5pt, solve_p3p};

}  // namespace jpo
