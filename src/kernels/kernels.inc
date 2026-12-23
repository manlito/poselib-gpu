// The kernels: sampler, minimal solvers and scores. One source for every backend that can compile C:
// the CPU backend (as C++, real = double and real = float), CUDA (nvcc) and Metal (MSL). The WGSL
// kernels (src/backend/webgpu/kernels.wgsl) are a port of this file, function by function.
//
// The solvers are ported from PoseLib (https://github.com/PoseLib/PoseLib), BSD-3-Clause:
//   Copyright (c) 2020, Viktor Larsson. All rights reserved.
//   relpose_5pt (Nister's five-point method), p3p (Ding et al., authors Yaqing Ding and Mark Shachkov),
//   the Sturm bracketing of misc/sturm.h and the cubic of misc/univariate.cc.
// See LICENSE.PoseLib for the full notice. Changes: no Eigen, no recursion, no heap, loops with fixed
// bounds, the trace constraints computed by polynomial products instead of generated code.
//
// Written in the subset the three compilers share. The file that includes it defines:
//   real                 float or double (a typedef)
//   jpo_u32              32-bit unsigned
//   JPO_FN               function qualifier
//   JPO_P                qualifier of a pointer to memory of the calling thread (MSL: thread)
//   JPO_PTS              type of a pointer into the point buffer (MSL: const device float*)
//   JPO_C(x)             a literal of type real
//   JPO_SQRT JPO_ABS JPO_CBRT JPO_ACOS JPO_COS
//   JPO_TOL              residual at which P3P's Newton steps stop (1e-10 in double)
//   JPO_CELL_DEPTH       bisections that may separate two roots
// No include guard: the CPU backend includes it twice, in two namespaces.

#define JPO_MAX_E 10   // essential matrices per five-point sample
#define JPO_MAX_P 4    // poses per P3P sample
#define JPO_REL_STRIDE 4  // x1 y1 x2 y2 (normalized image coordinates)
#define JPO_ABS_STRIDE 5  // x y (normalized image coordinates), X Y Z
#define JPO_BIG JPO_C(3.0e38)
#ifndef JPO_RSQRT
#define JPO_RSQRT(x) (JPO_C(1.0) / JPO_SQRT(x))
#endif
#ifndef JPO_POLISH_STEPS
#define JPO_POLISH_STEPS 1  // Gauss-Newton steps on each five-point solution
#endif

// ---------------------------------------------------------------------------------------------------
// Sampler. Counter based: the sample of (seed, problem, iteration) is the same on every backend.

JPO_FN jpo_u32 jpo_hash(jpo_u32 x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

JPO_FN jpo_u32 jpo_sample_base(jpo_u32 seed, jpo_u32 problem, jpo_u32 iter) {
  jpo_u32 h = jpo_hash(seed + 0x9e3779b9U);
  h = jpo_hash(h ^ problem);
  h = jpo_hash(h ^ iter);
  return h;
}

// m distinct indices below n (n >= m, m <= 5).
JPO_FN void jpo_sample(jpo_u32 base, jpo_u32 n, int m, JPO_P jpo_u32* idx) {
  for (int k = 0; k < m; ++k) {
    jpo_u32 v = jpo_hash(base + (jpo_u32)(k + 1) * 0x9e3779b9U) % n;
    for (int t = 0; t < m; ++t) {
      int clash = 0;
      for (int j = 0; j < k; ++j) {
        if (idx[j] == v) clash = 1;
      }
      if (clash == 0) break;
      v = (v + 1U) % n;
    }
    idx[k] = v;
  }
}

// ---------------------------------------------------------------------------------------------------
// Real roots of a polynomial of degree 10: isolated with the Sturm sequence (as PoseLib misc/sturm.h),
// then Halley's method inside the bracket.
//
// The line is cut into 16 cells, uniform in atan(z): the null-space basis has no preferred direction, so
// neither do the roots. A root z outside [-1, 1] is searched as w = 1 / z on the reversed polynomial, so
// every bracket lies in [-1, 1]. Each root is found by itself, by its number from the left: on a GPU the
// threads of a SIMD group then run the same loops, with no stack of intervals.

// Sign changes of the sequence at x.
JPO_FN int jpo_signchanges(JPO_P const real* svec, real x) {
  real f2 = svec[29];
  real f1 = svec[27] + x * svec[28];
  int neg_prev = f1 < JPO_C(0.0) ? 1 : 0;
  int count = ((f2 < JPO_C(0.0) ? 1 : 0) != neg_prev) ? 1 : 0;
  for (int i = 8; i >= 0; --i) {
    real f0 = (svec[3 * i] + x * svec[3 * i + 1]) * f1 + svec[3 * i + 2] * f2;
    int neg = f0 < JPO_C(0.0) ? 1 : 0;
    if (neg != neg_prev) count += 1;
    neg_prev = neg;
    f2 = f1;
    f1 = f0;
  }
  return count;
}

// The same at -infinity (side = 1) or infinity (side = 0), from the leading coefficients.
JPO_FN int jpo_signchanges_end(JPO_P const real* svec, int side) {
  int neg2 = svec[29] < JPO_C(0.0) ? 1 : 0;
  int neg1 = (svec[28] < JPO_C(0.0) ? 1 : 0) ^ side;
  int count = neg1 != neg2 ? 1 : 0;
  for (int i = 8; i >= 0; --i) {
    int flips = (svec[3 * i + 1] < JPO_C(0.0) ? 1 : 0) ^ side;  // from one polynomial to the next
    count += flips;
  }
  return count;
}

// c[0..10], constant term first -> the monic polynomial f[0..10] and its Sturm sequence, as the 30
// quotients needed to evaluate it. Returns 0 if the degree is below 10 or a coefficient is not finite.
JPO_FN int jpo_sturm_sequence(JPO_P const real* c, JPO_P real* fz, JPO_P real* svec) {
  if (!(JPO_ABS(c[10]) > JPO_C(0.0))) return 0;
  real c_inv = JPO_C(1.0) / c[10];
  real size = JPO_C(0.0);
  for (int i = 0; i < 10; ++i) {
    fz[i] = c[i] * c_inv;
    size += JPO_ABS(fz[i]);
  }
  fz[10] = JPO_C(1.0);
  if (!(size < JPO_BIG)) return 0;  // also catches NaN
  real f[33];
  for (int i = 0; i < 11; ++i) f[i] = fz[i];
  for (int i = 0; i < 10; ++i) f[11 + i] = fz[i + 1] * ((real)(i + 1) / JPO_C(10.0));
  int o1 = 0, o2 = 11, o3 = 22;
  for (int i = 0; i < 9; ++i) {
    real q1 = f[o1 + 10 - i] * f[o2 + 9 - i];
    real q0 = f[o1 + 9 - i] * f[o2 + 9 - i] - f[o1 + 10 - i] * f[o2 + 8 - i];
    f[o3] = f[o1] - q0 * f[o2];
    for (int j = 1; j < 9 - i; ++j) f[o3 + j] = f[o1 + j] - q1 * f[o2 + j - 1] - q0 * f[o2 + j];
    real lead = -JPO_ABS(f[o3 + 8 - i]);
    real li = JPO_C(1.0) / lead;
    for (int j = 0; j < 9 - i; ++j) f[o3 + j] = f[o3 + j] * li;
    int tmp = o1;
    o1 = o2;
    o2 = o3;
    o3 = tmp;
    svec[3 * i] = q0;
    svec[3 * i + 1] = q1;
    svec[3 * i + 2] = lead;
  }
  svec[27] = f[o1];
  svec[28] = f[o1 + 1];
  svec[29] = f[o2];
  return 1;
}

// tan(g pi / 16) for g = 0..4: the cells' ends in the charts z and 1 / z.
JPO_FN real jpo_cell_tan(int g) {
  if (g <= 0) return JPO_C(0.0);
  if (g == 1) return JPO_C(0.19891236737965801);
  if (g == 2) return JPO_C(0.41421356237309505);
  if (g == 3) return JPO_C(0.66817863791929892);
  return JPO_C(1.0);
}

// End g (0..16) of the cells, in the chart of the cells next to it (both charts agree at -1 and 1).
JPO_FN real jpo_cell_end(int g) {
  if (g <= 4) return -jpo_cell_tan(g);
  if (g <= 8) return -jpo_cell_tan(8 - g);
  if (g <= 12) return jpo_cell_tan(g - 8);
  return jpo_cell_tan(16 - g);
}

// The cell of every real root, from the left: cell[k] for the k-th root, and passed[g] roots left of end g.
JPO_FN int jpo_root_cells(JPO_P const real* svec, JPO_P int* cell, JPO_P int* passed) {
  int first = jpo_signchanges_end(svec, 1);
  int n = 0;
  passed[0] = 0;
  for (int g = 1; g <= 16; ++g) {
    int count;
    if (g == 16) {
      count = jpo_signchanges_end(svec, 0);
    } else {
      real x = jpo_cell_end(g);
      if (g < 4 || g > 12) x = JPO_C(1.0) / x;
      count = jpo_signchanges(svec, x);
    }
    passed[g] = first - count;
    for (int t = 0; t < 10; ++t) {
      if (n >= passed[g] || n >= 10) break;
      cell[n] = g - 1;
      n += 1;
    }
  }
  return n;
}

// Root number k. Returns 0 if there is none: rounding, or a root closer to root k - 1 than can be told.
JPO_FN int jpo_root(JPO_P const real* fz, JPO_P const real* svec, int k, int cell, int na, int nb, JPO_P real* root) {
  int outer = (cell < 4 || cell >= 12) ? 1 : 0;
  real a = jpo_cell_end(cell);
  real b = jpo_cell_end(cell + 1);
  int first = jpo_signchanges_end(svec, 1);
  for (int depth = 0; depth < JPO_CELL_DEPTH; ++depth) {
    if (nb - na <= 1) break;
    real m = (a + b) * JPO_C(0.5);
    int nm = first - jpo_signchanges(svec, outer != 0 ? JPO_C(1.0) / m : m);
    if (k < nm) {
      b = m;
      nb = nm;
    } else {
      a = m;
      na = nm;
    }
  }
  if (nb - na > 1 && k != na) return 0;
  real p[11];
  for (int i = 0; i < 11; ++i) p[i] = outer != 0 ? fz[10 - i] : fz[i];
  real fa = p[10], fb = p[10];
  for (int i = 9; i >= 0; --i) {
    fa = fa * a + p[i];
    fb = fb * b + p[i];
  }
  if ((fa < JPO_C(0.0)) == (fb < JPO_C(0.0))) return 0;
  // From the secant point; a step that leaves the bracket or does not halve is a bisection instead. The
  // error falls with the cube of the step, so a step under 5e-4 of the bracket is the last one.
  real dx = JPO_ABS(b - a);
  real tol = JPO_C(5.0e-4) * dx;
  real x = a + (b - a) * (fa / (fa - fb));
  if (!((x - a) * (x - b) < JPO_C(0.0))) x = (a + b) * JPO_C(0.5);
  for (int it = 0; it < 48; ++it) {
    real f = p[10] * x + p[9];
    real g = p[10];
    real h = JPO_C(0.0);
    for (int i = 8; i >= 0; --i) {
      h = h * x + g;
      g = g * x + f;
      f = f * x + p[i];
    }
    if ((f < JPO_C(0.0)) == (fa < JPO_C(0.0))) {
      a = x;
    } else {
      b = x;
    }
    real gg = g * g, fh = f * h;
    real step = f * g / (gg - fh);
    real nx = x - step;
    if ((nx - a) * (nx - b) <= JPO_C(0.0) && JPO_ABS(step) <= JPO_C(0.5) * dx && gg > JPO_ABS(fh)) {
      x = nx;
      dx = JPO_ABS(step);
    } else {
      dx = JPO_ABS(b - a) * JPO_C(0.5);
      x = (a + b) * JPO_C(0.5);
    }
    if (!(dx > tol)) break;
  }
  root[0] = outer != 0 ? JPO_C(1.0) / x : x;
  return 1;
}

// ---------------------------------------------------------------------------------------------------
// Five-point relative pose (Nister). b1, b2: five unit bearings each (5x3). E: up to 10 essential
// matrices, row major, each of unit Frobenius norm, with b2' E b1 = 0.
//
// In three steps, so that a caller can drop solutions before paying for the last one: jpo_5pt_setup
// (null space, constraints, elimination), jpo_root and jpo_5pt_xy (one solution x, y, z) and jpo_5pt_polish.

// Adds the product of a quadric q (x2 xy xz x y2 yz y z2 z 1) and entry e of E(x, y, z) to the cubic c,
// in Nister's order: x3 y3 x2y xy2 x2z x2 y2z y2 xyz xy | xz2 xz x yz2 yz y z3 z2 z 1.
JPO_FN void jpo_add_cubic(JPO_P const real* q, JPO_P const real* N, int e, JPO_P real* c) {
  real x = N[e], y = N[9 + e], z = N[18 + e], w = N[27 + e];
  real q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3], q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7], q8 = q[8], q9 = q[9];
  c[0] += q0 * x;
  c[1] += q4 * y;
  c[2] += q0 * y + q1 * x;
  c[3] += q1 * y + q4 * x;
  c[4] += q0 * z + q2 * x;
  c[5] += q0 * w + q3 * x;
  c[6] += q4 * z + q5 * y;
  c[7] += q4 * w + q6 * y;
  c[8] += q1 * z + q2 * y + q5 * x;
  c[9] += q1 * w + q3 * y + q6 * x;
  c[10] += q2 * z + q7 * x;
  c[11] += q2 * w + q3 * z + q8 * x;
  c[12] += q3 * w + q9 * x;
  c[13] += q5 * z + q7 * y;
  c[14] += q5 * w + q6 * z + q8 * y;
  c[15] += q6 * w + q9 * y;
  c[16] += q7 * z;
  c[17] += q7 * w + q8 * z;
  c[18] += q8 * w + q9 * z;
  c[19] += q9 * w;
}

// Adds s times the product of entries e and f of E(x, y, z) to the quadric q.
JPO_FN void jpo_add_quadric(JPO_P const real* N, int e, int f, real s, JPO_P real* q) {
  real a0 = s * N[e], a1 = s * N[9 + e], a2 = s * N[18 + e], a3 = s * N[27 + e];
  real b0 = N[f], b1 = N[9 + f], b2 = N[18 + f], b3 = N[27 + f];
  q[0] += a0 * b0;
  q[1] += a0 * b1 + a1 * b0;
  q[2] += a0 * b2 + a2 * b0;
  q[3] += a0 * b3 + a3 * b0;
  q[4] += a1 * b1;
  q[5] += a1 * b2 + a2 * b1;
  q[6] += a1 * b3 + a3 * b1;
  q[7] += a2 * b2;
  q[8] += a2 * b3 + a3 * b2;
  q[9] += a3 * b3;
}

// N: the four null vectors, E(x, y, z) = x N0 + y N1 + z N2 + N3. A: six eliminated constraints,
// 6x10, with the leading monomials x2z x2 y2z y2 xyz xy; its rows pair up into three equations
// x p(z) + y q(z) + r(z) = 0. c: the determinant of [p q r], degree 10 in z. Returns 0 on failure.
JPO_FN int jpo_5pt_setup(JPO_P const real* b1, JPO_P const real* b2, JPO_P real* N, JPO_P real* A, JPO_P real* c) {
  // Null space of the 5x9 epipolar constraints by Householder reflections of their transpose.
  real V[45];
  for (int k = 0; k < 5; ++k) {
    real col[9];
    for (int r = 0; r < 3; ++r) {
      for (int i = 0; i < 3; ++i) col[3 * r + i] = b2[3 * k + r] * b1[3 * k + i];
    }
    for (int j = 0; j < k; ++j) {
      real d = JPO_C(0.0);
      for (int i = j; i < 9; ++i) d += V[9 * j + i] * col[i];
      d = d * JPO_C(2.0);
      for (int i = j; i < 9; ++i) col[i] -= d * V[9 * j + i];
    }
    real tail = JPO_C(0.0);
    for (int i = k + 1; i < 9; ++i) tail += col[i] * col[i];
    real nrm = JPO_SQRT(tail + col[k] * col[k]);
    if (!(nrm > JPO_C(0.0))) return 0;
    real head = col[k] + (col[k] < JPO_C(0.0) ? -nrm : nrm);
    real vn = JPO_RSQRT(tail + head * head);
    V[9 * k + k] = head * vn;
    for (int i = k + 1; i < 9; ++i) V[9 * k + i] = col[i] * vn;
  }
  for (int v = 0; v < 4; ++v) {
    real q[9];
    for (int i = 0; i < 9; ++i) q[i] = JPO_C(0.0);
    q[5 + v] = JPO_C(1.0);
    for (int k = 4; k >= 0; --k) {
      real d = JPO_C(0.0);
      for (int i = k; i < 9; ++i) d += V[9 * k + i] * q[i];
      d = d * JPO_C(2.0);
      for (int i = k; i < 9; ++i) q[i] -= d * V[9 * k + i];
    }
    for (int i = 0; i < 9; ++i) N[9 * v + i] = q[i];
  }

  // The ten cubic constraints, 10x20: 2 E E' E - trace(E E') E = 0 and det(E) = 0.
  real C[200];
  {
    // L = E E' - 0.5 trace(E E') I, symmetric: 00 01 02 11 12 22.
    real L[60];
    for (int i = 0; i < 60; ++i) L[i] = JPO_C(0.0);
    int at = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) jpo_add_quadric(N, 3 * i + k, 3 * j + k, JPO_C(1.0), L + at);
        at += 10;
      }
    }
    for (int m = 0; m < 10; ++m) {
      real tr = JPO_C(0.5) * (L[m] + L[30 + m] + L[50 + m]);
      L[m] -= tr;
      L[30 + m] -= tr;
      L[50 + m] -= tr;
    }
    for (int i = 0; i < 3; ++i) {
      int l0 = 10 * i;                        // L[i][0], [1], [2]
      int l1 = i == 0 ? 10 : 20 + 10 * i;     // 10 30 40
      int l2 = i == 0 ? 20 : 30 + 10 * i;     // 20 40 50
      for (int j = 0; j < 3; ++j) {
        real t[20];
        for (int m = 0; m < 20; ++m) t[m] = JPO_C(0.0);
        jpo_add_cubic(L + l0, N, j, t);
        jpo_add_cubic(L + l1, N, 3 + j, t);
        jpo_add_cubic(L + l2, N, 6 + j, t);
        for (int m = 0; m < 20; ++m) C[20 * (3 * i + j) + m] = t[m];
      }
    }
    // det(E), expanded along the first row.
    real t[20];
    for (int m = 0; m < 20; ++m) t[m] = JPO_C(0.0);
    for (int i = 0; i < 3; ++i) {
      int c1 = i == 2 ? 0 : i + 1;
      int c2 = i == 0 ? 2 : i - 1;
      real minor[10];
      for (int m = 0; m < 10; ++m) minor[m] = JPO_C(0.0);
      jpo_add_quadric(N, 3 + c1, 6 + c2, JPO_C(1.0), minor);
      jpo_add_quadric(N, 3 + c2, 6 + c1, JPO_C(-1.0), minor);
      jpo_add_cubic(minor, N, i, t);
    }
    for (int m = 0; m < 20; ++m) C[180 + m] = t[m];
  }

  // Gaussian elimination of columns 0..9 with row pivoting, then back-substitution into columns 10..19
  // of the six rows that are used.
  for (int col = 0; col < 10; ++col) {
    int piv = col;
    real best = JPO_ABS(C[20 * col + col]);
    for (int r = col + 1; r < 10; ++r) {
      real v = JPO_ABS(C[20 * r + col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (!(best > JPO_C(0.0))) return 0;
    real row[20];
    real inv = JPO_C(1.0) / C[20 * piv + col];
    for (int j = col + 1; j < 20; ++j) {
      row[j] = C[20 * piv + j] * inv;
      C[20 * piv + j] = C[20 * col + j];
      C[20 * col + j] = row[j];
    }
    C[20 * piv + col] = C[20 * col + col];
    for (int r = col + 1; r < 10; ++r) {
      real f = C[20 * r + col];
      for (int j = col + 1; j < 20; ++j) C[20 * r + j] -= f * row[j];
    }
  }
  for (int r = 9; r >= 4; --r) {
    real row[10];
    for (int j = 0; j < 10; ++j) row[j] = C[20 * r + 10 + j];
    for (int k = r + 1; k < 10; ++k) {
      real f = C[20 * r + k];
      for (int j = 0; j < 10; ++j) row[j] -= f * A[10 * (k - 4) + j];
    }
    for (int j = 0; j < 10; ++j) A[10 * (r - 4) + j] = row[j];
  }

  // P[i][d], Q[i][d], R[i][d]: coefficient of z^d.
  real P[12], Q[12], R[15];
  for (int i = 0; i < 3; ++i) {
    int ra = 20 * i;
    int rb = ra + 10;
    P[4 * i + 0] = A[ra + 2];
    P[4 * i + 1] = A[ra + 1] - A[rb + 2];
    P[4 * i + 2] = A[ra + 0] - A[rb + 1];
    P[4 * i + 3] = -A[rb + 0];
    Q[4 * i + 0] = A[ra + 5];
    Q[4 * i + 1] = A[ra + 4] - A[rb + 5];
    Q[4 * i + 2] = A[ra + 3] - A[rb + 4];
    Q[4 * i + 3] = -A[rb + 3];
    R[5 * i + 0] = A[ra + 9];
    R[5 * i + 1] = A[ra + 8] - A[rb + 9];
    R[5 * i + 2] = A[ra + 7] - A[rb + 8];
    R[5 * i + 3] = A[ra + 6] - A[rb + 7];
    R[5 * i + 4] = -A[rb + 6];
  }
  for (int i = 0; i < 11; ++i) c[i] = JPO_C(0.0);
  for (int t = 0; t < 3; ++t) {
    int j = t == 2 ? 0 : t + 1;
    int k = t == 0 ? 2 : t - 1;
    real mnr[8];
    for (int d = 0; d < 8; ++d) mnr[d] = JPO_C(0.0);
    for (int a = 0; a < 4; ++a) {
      for (int b = 0; b < 5; ++b) mnr[a + b] += Q[4 * j + a] * R[5 * k + b] - Q[4 * k + a] * R[5 * j + b];
    }
    for (int a = 0; a < 4; ++a) {
      for (int d = 0; d < 8; ++d) c[a + d] += P[4 * t + a] * mnr[d];
    }
  }
  return 1;
}

// x and y of a root z, from the two of the three equations with the largest determinant.
JPO_FN int jpo_5pt_xy(JPO_P const real* A, real z, JPO_P real* xyz) {
  real bx[3], by[3], bb[3];
  for (int i = 0; i < 3; ++i) {
    int ra = 20 * i;
    int rb = ra + 10;
    bx[i] = ((A[ra] - A[rb + 1] - A[rb] * z) * z + (A[ra + 1] - A[rb + 2])) * z + A[ra + 2];
    by[i] = ((A[ra + 3] - A[rb + 4] - A[rb + 3] * z) * z + (A[ra + 4] - A[rb + 5])) * z + A[ra + 5];
    bb[i] = (((A[ra + 6] - A[rb + 7] - A[rb + 6] * z) * z + (A[ra + 7] - A[rb + 8])) * z + (A[ra + 8] - A[rb + 9])) * z +
            A[ra + 9];
  }
  real det = bx[0] * by[1] - bx[1] * by[0];
  real nx = bb[1] * by[0] - bb[0] * by[1];
  real ny = bx[1] * bb[0] - bx[0] * bb[1];
  for (int i = 0; i < 2; ++i) {
    real d = bx[i] * by[2] - bx[2] * by[i];
    if (JPO_ABS(d) > JPO_ABS(det)) {
      det = d;
      nx = bb[2] * by[i] - bb[i] * by[2];
      ny = bx[2] * bb[i] - bx[i] * bb[2];
    }
  }
  if (!(JPO_ABS(det) > JPO_C(0.0))) return 0;
  real di = JPO_C(1.0) / det;
  xyz[0] = nx * di;
  xyz[1] = ny * di;
  xyz[2] = z;
  return 1;
}

// Gauss-Newton steps on the six eliminated constraints: what single precision loses in the roots.
JPO_FN void jpo_5pt_polish(JPO_P const real* A, JPO_P real* xyz) {
  real x = xyz[0], y = xyz[1], z = xyz[2];
  for (int it = 0; it < JPO_POLISH_STEPS; ++it) {
    real xx = x * x, yy = y * y;
    real xy = x * y, xz = x * z, yz = y * z;
    real lead[6] = {xx * z, xx, yy * z, yy, xy * z, xy};
    real lead_x[6] = {JPO_C(2.0) * xz, JPO_C(2.0) * x, JPO_C(0.0), JPO_C(0.0), yz, y};
    real lead_y[6] = {JPO_C(0.0), JPO_C(0.0), JPO_C(2.0) * yz, JPO_C(2.0) * y, xz, x};
    real lead_z[6] = {xx, JPO_C(0.0), yy, JPO_C(0.0), xy, JPO_C(0.0)};
    real a00 = JPO_C(0.0), a01 = JPO_C(0.0), a02 = JPO_C(0.0), a11 = JPO_C(0.0), a12 = JPO_C(0.0), a22 = JPO_C(0.0);
    real g0 = JPO_C(0.0), g1 = JPO_C(0.0), g2 = JPO_C(0.0);
    for (int r = 0; r < 6; ++r) {
      int o = 10 * r;
      real c0 = A[o], c1 = A[o + 1], c2 = A[o + 2], c3 = A[o + 3], c4 = A[o + 4];
      real c5 = A[o + 5], c6 = A[o + 6], c7 = A[o + 7], c8 = A[o + 8], c9 = A[o + 9];
      real px = (c0 * z + c1) * z + c2;  // the row is x px(z) + y py(z) + p1(z)
      real py = (c3 * z + c4) * z + c5;
      real f = lead[r] + x * px + y * py + ((c6 * z + c7) * z + c8) * z + c9;
      real fx = lead_x[r] + px;
      real fy = lead_y[r] + py;
      real fz = lead_z[r] + x * (JPO_C(2.0) * c0 * z + c1) + y * (JPO_C(2.0) * c3 * z + c4) +
                (JPO_C(3.0) * c6 * z + JPO_C(2.0) * c7) * z + c8;
      a00 += fx * fx;
      a01 += fx * fy;
      a02 += fx * fz;
      a11 += fy * fy;
      a12 += fy * fz;
      a22 += fz * fz;
      g0 += fx * f;
      g1 += fy * f;
      g2 += fz * f;
    }
    // Solve the 3x3 normal equations by cofactors.
    real c00 = a11 * a22 - a12 * a12;
    real c01 = a02 * a12 - a01 * a22;
    real c02 = a01 * a12 - a02 * a11;
    real dt = a00 * c00 + a01 * c01 + a02 * c02;
    real c11 = a00 * a22 - a02 * a02;
    real c12 = a01 * a02 - a00 * a12;
    real c22 = a00 * a11 - a01 * a01;
    real idt = JPO_C(1.0) / dt;
    real dx = (c00 * g0 + c01 * g1 + c02 * g2) * idt;
    real dy = (c01 * g0 + c11 * g1 + c12 * g2) * idt;
    real dz = (c02 * g0 + c12 * g1 + c22 * g2) * idt;
    if (!(JPO_ABS(dx) + JPO_ABS(dy) + JPO_ABS(dz) < JPO_BIG)) break;
    x -= dx;
    y -= dy;
    z -= dz;
  }
  xyz[0] = x;
  xyz[1] = y;
  xyz[2] = z;
}

// E(x, y, z) of unit norm. Returns 0 where it has none.
JPO_FN int jpo_5pt_essential(JPO_P const real* N, JPO_P const real* xyz, JPO_P real* E) {
  real x = xyz[0], y = xyz[1], z = xyz[2];
  real nrm2 = x * x + y * y + z * z + JPO_C(1.0);
  if (!(nrm2 < JPO_BIG)) return 0;
  real inv = JPO_RSQRT(nrm2);
  for (int i = 0; i < 9; ++i) E[i] = (N[i] * x + N[9 + i] * y + N[18 + i] * z + N[27 + i]) * inv;
  return 1;
}

// All solutions; returns how many.
JPO_FN int jpo_relpose_5pt(JPO_P const real* b1, JPO_P const real* b2, JPO_P real* E) {
  real N[36], A[60], c[11], fz[11], svec[30];
  int cell[10], passed[17];
  if (jpo_5pt_setup(b1, b2, N, A, c) == 0) return 0;
  if (jpo_sturm_sequence(c, fz, svec) == 0) return 0;
  int n_roots = jpo_root_cells(svec, cell, passed);
  int n = 0;
  for (int k = 0; k < n_roots; ++k) {
    real z, xyz[3];
    if (jpo_root(fz, svec, k, cell[k], passed[cell[k]], passed[cell[k] + 1], &z) == 0) continue;
    if (jpo_5pt_xy(A, z, xyz) == 0) continue;
    jpo_5pt_polish(A, xyz);
    n += jpo_5pt_essential(N, xyz, E + 9 * n);
  }
  return n;
}

// ---------------------------------------------------------------------------------------------------
// P3P (Ding et al., "Revisiting the P3P Problem"). xin: three unit bearings (3x3), Xin: three points
// (3x3). P: up to 4 poses, each 12 values: R row major (9), then t; a point maps to R X + t.

JPO_FN int jpo_cubic_single_real(real c2, real c1, real c0, JPO_P real* root) {
  real a = c1 - c2 * c2 / JPO_C(3.0);
  real b = (JPO_C(2.0) * c2 * c2 * c2 - JPO_C(9.0) * c2 * c1) / JPO_C(27.0) + c0;
  real c = b * b / JPO_C(4.0) + a * a * a / JPO_C(27.0);
  if (c != JPO_C(0.0)) {
    if (c > JPO_C(0.0)) {
      c = JPO_SQRT(c);
      b *= JPO_C(-0.5);
      root[0] = JPO_CBRT(b + c) + JPO_CBRT(b - c) - c2 / JPO_C(3.0);
      return 1;
    }
    c = JPO_C(3.0) * b / (JPO_C(2.0) * a) * JPO_SQRT(JPO_C(-3.0) / a);
    if (c > JPO_C(1.0)) c = JPO_C(1.0);
    if (c < JPO_C(-1.0)) c = JPO_C(-1.0);
    root[0] = JPO_C(2.0) * JPO_SQRT(-a / JPO_C(3.0)) * JPO_COS(JPO_ACOS(c) / JPO_C(3.0)) - c2 / JPO_C(3.0);
  } else {
    root[0] = -c2 / JPO_C(3.0) + (a != JPO_C(0.0) ? (JPO_C(3.0) * b / a) : JPO_C(0.0));
  }
  return 0;
}

JPO_FN int jpo_root2real(real b, real c, JPO_P real* r) {
  real v = b * b - JPO_C(4.0) * c;
  if (v < JPO_C(-1.0e-12)) {
    r[0] = JPO_C(-0.5) * b;
    r[1] = r[0];
    return 0;
  }
  if (v < JPO_C(0.0)) {
    r[0] = JPO_C(-0.5) * b;
    r[1] = JPO_C(-2.0);
    return 1;
  }
  real y = JPO_SQRT(v);
  if (b < JPO_C(0.0)) {
    r[0] = JPO_C(0.5) * (-b + y);
    r[1] = JPO_C(0.5) * (-b - y);
  } else {
    r[0] = JPO_C(2.0) * c / (-b + y);
    r[1] = JPO_C(2.0) * c / (-b - y);
  }
  return 1;
}

JPO_FN int jpo_p3p(JPO_P const real* xin, JPO_P const real* Xin, JPO_P real* P) {
  real x[9], X[9];
  for (int i = 0; i < 9; ++i) {
    x[i] = xin[i];
    X[i] = Xin[i];
  }
  real X01[3], X02[3], X12[3];
  for (int i = 0; i < 3; ++i) {
    X01[i] = X[i] - X[3 + i];
    X02[i] = X[i] - X[6 + i];
    X12[i] = X[3 + i] - X[6 + i];
  }
  real a01 = X01[0] * X01[0] + X01[1] * X01[1] + X01[2] * X01[2];
  real a02 = X02[0] * X02[0] + X02[1] * X02[1] + X02[2] * X02[2];
  real a12 = X12[0] * X12[0] + X12[1] * X12[1] + X12[2] * X12[2];

  // Reorder so that the largest distance is between points 1 and 2.
  if (a01 > a02) {
    if (a01 > a12) {
      for (int i = 0; i < 3; ++i) {
        real t = x[i];
        x[i] = x[6 + i];
        x[6 + i] = t;
        t = X[i];
        X[i] = X[6 + i];
        X[6 + i] = t;
        X01[i] = -X12[i];
        X02[i] = -X02[i];
      }
      real t = a01;
      a01 = a12;
      a12 = t;
    }
  } else if (a02 > a12) {
    for (int i = 0; i < 3; ++i) {
      real t = x[i];
      x[i] = x[3 + i];
      x[3 + i] = t;
      t = X[i];
      X[i] = X[3 + i];
      X[3 + i] = t;
      X01[i] = -X01[i];
      X02[i] = X12[i];
    }
    real t = a02;
    a02 = a12;
    a12 = t;
  }
  if (!(a12 > JPO_C(0.0))) return 0;

  real a12d = JPO_C(1.0) / a12;
  real a = a01 * a12d;
  real b = a02 * a12d;
  real m01 = x[0] * x[3] + x[1] * x[4] + x[2] * x[5];
  real m02 = x[0] * x[6] + x[1] * x[7] + x[2] * x[8];
  real m12 = x[3] * x[6] + x[4] * x[7] + x[5] * x[8];

  real m12sq = -m12 * m12 + JPO_C(1.0);
  real m02sq = JPO_C(-1.0) + m02 * m02;
  real m01sq = JPO_C(-1.0) + m01 * m01;
  real ab = a * b;
  real bsq = b * b;
  real asq = a * a;
  real m013 = JPO_C(-2.0) + JPO_C(2.0) * m01 * m02 * m12;
  real bsqm12sq = bsq * m12sq;
  real asqm12sq = asq * m12sq;
  real abm12sq = JPO_C(2.0) * ab * m12sq;

  real k3_inv = JPO_C(1.0) / (bsqm12sq + b * m02sq);
  real k2 = k3_inv * ((JPO_C(-1.0) + a) * m02sq + abm12sq + bsqm12sq + b * m013);
  real k1 = k3_inv * (asqm12sq + abm12sq + a * m013 + (JPO_C(-1.0) + b) * m01sq);
  real k0 = k3_inv * (asqm12sq + a * m01sq);
  if (!(JPO_ABS(k2) < JPO_BIG) || !(JPO_ABS(k1) < JPO_BIG) || !(JPO_ABS(k0) < JPO_BIG)) return 0;

  real s;
  int G = jpo_cubic_single_real(k2, k1, k0, &s);

  real Cm[9];
  Cm[0] = -a + s * (JPO_C(1.0) - b);
  Cm[1] = -m02 * s;
  Cm[2] = a * m12 + b * m12 * s;
  Cm[3] = Cm[1];
  Cm[4] = s + JPO_C(1.0);
  Cm[5] = -m01;
  Cm[6] = Cm[2];
  Cm[7] = Cm[5];
  Cm[8] = -a - b * s + JPO_C(1.0);

  // Factor the degenerate conic into two lines p, q.
  real pq[6];
  {
    real adj[9];
    adj[0] = -(Cm[4] * Cm[8] - Cm[5] * Cm[7]);
    adj[1] = -(Cm[2] * Cm[7] - Cm[1] * Cm[8]);
    adj[2] = -(Cm[1] * Cm[5] - Cm[2] * Cm[4]);
    adj[3] = -(Cm[5] * Cm[6] - Cm[3] * Cm[8]);
    adj[4] = -(Cm[0] * Cm[8] - Cm[2] * Cm[6]);
    adj[5] = -(Cm[2] * Cm[3] - Cm[0] * Cm[5]);
    adj[6] = -(Cm[3] * Cm[7] - Cm[4] * Cm[6]);
    adj[7] = -(Cm[1] * Cm[6] - Cm[0] * Cm[7]);
    adj[8] = -(Cm[0] * Cm[4] - Cm[1] * Cm[3]);
    int col = 2;
    if (adj[0] > adj[4]) {
      if (adj[0] > adj[8]) col = 0;
    } else if (adj[4] > adj[8]) {
      col = 1;
    }
    real dd = adj[4 * col];
    if (!(dd > JPO_C(0.0))) return 0;
    real inv = JPO_C(1.0) / JPO_SQRT(dd);
    real v0 = adj[col] * inv;
    real v1 = adj[3 + col] * inv;
    real v2 = adj[6 + col] * inv;
    Cm[1] -= v2;
    Cm[2] += v1;
    Cm[5] -= v0;
    Cm[3] += v2;
    Cm[6] -= v1;
    Cm[7] += v0;
    pq[0] = Cm[0];
    pq[1] = Cm[3];
    pq[2] = Cm[6];
    pq[3] = Cm[0];
    pq[4] = Cm[1];
    pq[5] = Cm[2];
  }

  // XX = inverse of [X01 X02 X01 x X02] (columns).
  real XX[9];
  {
    real M[9];
    real cr0 = X01[1] * X02[2] - X01[2] * X02[1];
    real cr1 = X01[2] * X02[0] - X01[0] * X02[2];
    real cr2 = X01[0] * X02[1] - X01[1] * X02[0];
    M[0] = X01[0];
    M[1] = X02[0];
    M[2] = cr0;
    M[3] = X01[1];
    M[4] = X02[1];
    M[5] = cr1;
    M[6] = X01[2];
    M[7] = X02[2];
    M[8] = cr2;
    real det = M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) +
               M[2] * (M[3] * M[7] - M[4] * M[6]);
    if (!(JPO_ABS(det) > JPO_C(0.0))) return 0;
    real id = JPO_C(1.0) / det;
    XX[0] = (M[4] * M[8] - M[5] * M[7]) * id;
    XX[1] = (M[2] * M[7] - M[1] * M[8]) * id;
    XX[2] = (M[1] * M[5] - M[2] * M[4]) * id;
    XX[3] = (M[5] * M[6] - M[3] * M[8]) * id;
    XX[4] = (M[0] * M[8] - M[2] * M[6]) * id;
    XX[5] = (M[2] * M[3] - M[0] * M[5]) * id;
    XX[6] = (M[3] * M[7] - M[4] * M[6]) * id;
    XX[7] = (M[1] * M[6] - M[0] * M[7]) * id;
    XX[8] = (M[0] * M[4] - M[1] * M[3]) * id;
  }

  int n_sols = 0;
  for (int i = 0; i < 2; ++i) {
    real p0 = pq[3 * i];
    real p1 = pq[3 * i + 1];
    real p2 = pq[3 * i + 2];
    int switch_12 = JPO_ABS(p0) <= JPO_ABS(p1) ? 1 : 0;
    real w0, w1, cb, cc;
    if (switch_12 != 0) {
      w0 = -p0 / p1;
      w1 = -p2 / p1;
      real ca = JPO_C(1.0) / (w1 * w1 - b);
      cb = JPO_C(2.0) * (b * m12 - m02 * w1 + w0 * w1) * ca;
      cc = (w0 * w0 - JPO_C(2.0) * m02 * w0 - b + JPO_C(1.0)) * ca;
    } else {
      w0 = -p1 / p0;
      w1 = -p2 / p0;
      real ca = JPO_C(1.0) / (-a * w1 * w1 + JPO_C(2.0) * a * m12 * w1 - a + JPO_C(1.0));
      cb = JPO_C(2.0) * (a * m12 * w0 - m01 - a * w0 * w1) * ca;
      cc = (JPO_C(1.0) - a * w0 * w0) * ca;
    }
    real taus[2];
    if (jpo_root2real(cb, cc, taus) == 0) continue;
    for (int ti = 0; ti < 2; ++ti) {
      real tau = taus[ti];
      if (!(tau > JPO_C(0.0))) continue;
      real d0, d1, d2;
      if (switch_12 != 0) {
        d2 = JPO_SQRT(a12 / (tau * (tau - JPO_C(2.0) * m12) + JPO_C(1.0)));
        d1 = tau * d2;
        d0 = w0 * d2 + w1 * d1;
        if (!(d0 >= JPO_C(0.0))) continue;
      } else {
        d0 = JPO_SQRT(a01 / (tau * (tau - JPO_C(2.0) * m01) + JPO_C(1.0)));
        d1 = tau * d0;
        d2 = w0 * d0 + w1 * d1;
        if (!(d2 >= JPO_C(0.0))) continue;
      }
      // A few Newton steps on the three distance equations.
      for (int iter = 0; iter < 5; ++iter) {
        real r1 = d0 * d0 - JPO_C(2.0) * d0 * d1 * m01 + d1 * d1 - a01;
        real r2 = d0 * d0 - JPO_C(2.0) * d0 * d2 * m02 + d2 * d2 - a02;
        real r3 = d1 * d1 - JPO_C(2.0) * d1 * d2 * m12 + d2 * d2 - a12;
        if (JPO_ABS(r1) + JPO_ABS(r2) + JPO_ABS(r3) < JPO_TOL) break;
        real x11 = d0 - d1 * m01;
        real x12 = d1 - d0 * m01;
        real x21 = d0 - d2 * m02;
        real x23 = d2 - d0 * m02;
        real x32 = d1 - d2 * m12;
        real x33 = d2 - d1 * m12;
        real den = x11 * x23 * x32 + x12 * x21 * x33;
        if (!(JPO_ABS(den) > JPO_C(0.0))) break;
        real detJ = JPO_C(0.5) / den;
        d0 += (-x23 * x32 * r1 - x12 * x33 * r2 + x12 * x23 * r3) * detJ;
        d1 += (-x21 * x33 * r1 + x11 * x33 * r2 - x11 * x23 * r3) * detJ;
        d2 += (x21 * x32 * r1 - x11 * x32 * r2 - x12 * x21 * r3) * detJ;
      }
      real v1[3], v2[3], v3[3];
      for (int k = 0; k < 3; ++k) {
        v1[k] = d0 * x[k] - d1 * x[3 + k];
        v2[k] = d0 * x[k] - d2 * x[6 + k];
      }
      v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
      v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
      v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
      int o = 12 * n_sols;
      for (int r = 0; r < 3; ++r) {
        for (int cI = 0; cI < 3; ++cI) P[o + 3 * r + cI] = v1[r] * XX[cI] + v2[r] * XX[3 + cI] + v3[r] * XX[6 + cI];
      }
      int ok = 1;
      for (int r = 0; r < 3; ++r) {
        real tr = d0 * x[r] - (P[o + 3 * r] * X[0] + P[o + 3 * r + 1] * X[1] + P[o + 3 * r + 2] * X[2]);
        P[o + 9 + r] = tr;
        if (!(JPO_ABS(tr) < JPO_BIG)) ok = 0;
      }
      if (ok != 0 && n_sols < JPO_MAX_P) n_sols += 1;
    }
    if (n_sols > 0 && G != 0) break;
    if (n_sols >= JPO_MAX_P) break;
  }
  return n_sols;
}

// ---------------------------------------------------------------------------------------------------
// Scores. Truncated squared error (MSAC) in units of the squared threshold: each point adds
// min(r2 / thr2, 1). A score that passes `bound` cannot win, so the loop stops there; the value
// returned is then only known to be above the bound.
//
// Early rejection: points are visited from `start` (a per-hypothesis offset, so that the first pre_k
// points are a different subset for every hypothesis). A hypothesis with fewer than pre_min inliers
// among its first pre_k points is dropped (JPO_BIG). The host chooses pre_min so that a hypothesis as
// good as the best so far passes with probability 0.999 (core/estimator.cpp); pre_min = 0 turns the
// test off. pre_k is a multiple of 16.

// The frames of an essential matrix (PoseLib motion_from_essential): W and V, orthonormal, their vectors
// in rows, such that its rotations are R = sg (w0 v0' + w1 v1') + w2 v2' for sg = 1, -1 and its translation
// is w2 up to the sign. No singular value decomposition: cross products of the columns of E. Motion number
// m = 0..3: sg = 1 for m < 2, t = w2 for even m.
JPO_FN void jpo_essential_frames(JPO_P const real* E, JPO_P real* W, JPO_P real* V) {
  real u12[3], u13[3], u23[3];
  u12[0] = E[3] * E[7] - E[6] * E[4];
  u12[1] = E[6] * E[1] - E[0] * E[7];
  u12[2] = E[0] * E[4] - E[3] * E[1];
  u13[0] = E[3] * E[8] - E[6] * E[5];
  u13[1] = E[6] * E[2] - E[0] * E[8];
  u13[2] = E[0] * E[5] - E[3] * E[2];
  u23[0] = E[4] * E[8] - E[7] * E[5];
  u23[1] = E[7] * E[2] - E[1] * E[8];
  u23[2] = E[1] * E[5] - E[4] * E[2];
  real n12 = u12[0] * u12[0] + u12[1] * u12[1] + u12[2] * u12[2];
  real n13 = u13[0] * u13[0] + u13[1] * u13[1] + u13[2] * u13[2];
  real n23 = u23[0] * u23[0] + u23[1] * u23[1] + u23[2] * u23[2];
  int use13 = n13 >= n12 ? 1 : 0;
  int use23 = n23 >= (use13 != 0 ? n13 : n12) ? 1 : 0;
  for (int i = 0; i < 3; ++i) {
    W[3 + i] = use23 != 0 ? E[3 * i + 1] : E[3 * i];
    W[6 + i] = use23 != 0 ? u23[i] : (use13 != 0 ? u13[i] : u12[i]);
  }
  real i1 = JPO_RSQRT(W[3] * W[3] + W[4] * W[4] + W[5] * W[5]);
  real i2 = JPO_RSQRT(W[6] * W[6] + W[7] * W[7] + W[8] * W[8]);
  for (int i = 0; i < 3; ++i) {
    W[3 + i] *= i1;
    W[6 + i] *= i2;
  }
  W[0] = W[4] * W[8] - W[5] * W[7];
  W[1] = W[5] * W[6] - W[3] * W[8];
  W[2] = W[3] * W[7] - W[4] * W[6];
  for (int i = 0; i < 3; ++i) {
    V[i] = W[3] * E[i] + W[4] * E[3 + i] + W[5] * E[6 + i];
    V[3 + i] = -(W[0] * E[i] + W[1] * E[3 + i] + W[2] * E[6 + i]);
  }
  real iv = JPO_RSQRT(V[0] * V[0] + V[1] * V[1] + V[2] * V[2]);
  for (int i = 0; i < 3; ++i) V[i] *= iv;
  real d = V[0] * V[3] + V[1] * V[4] + V[2] * V[5];
  for (int i = 0; i < 3; ++i) V[3 + i] -= d * V[i];
  iv = JPO_RSQRT(V[3] * V[3] + V[4] * V[4] + V[5] * V[5]);
  for (int i = 0; i < 3; ++i) V[3 + i] *= iv;
  V[6] = V[1] * V[5] - V[2] * V[4];
  V[7] = V[2] * V[3] - V[0] * V[5];
  V[8] = V[0] * V[4] - V[1] * V[3];
}

// Motion m of the frames: R row major, then t.
JPO_FN void jpo_motion(JPO_P const real* W, JPO_P const real* V, int m, JPO_P real* P) {
  real sg = m < 2 ? JPO_C(1.0) : JPO_C(-1.0);
  real st = (m & 1) == 0 ? JPO_C(1.0) : JPO_C(-1.0);
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) P[3 * r + c] = sg * (W[r] * V[c] + W[3 + r] * V[3 + c]) + W[6 + r] * V[6 + c];
    P[9 + r] = st * W[6 + r];
  }
}

// The motion that has the five sample points in front of both cameras (jpo_cheirality), or -1: at most one
// of the four does. In the frames V and W the rotations are diag(sg, sg, 1) and the translation is the third
// axis, so the first point tells which one, and the others are tested with that.
JPO_FN int jpo_front_motion(JPO_P const real* W, JPO_P const real* V, JPO_P const real* b1, JPO_P const real* b2) {
  int m = -1;
  real sg = JPO_C(1.0), st = JPO_C(1.0);
  for (int k = 0; k < 5; ++k) {
    real p0 = b1[3 * k], p1 = b1[3 * k + 1], p2 = b1[3 * k + 2];
    real q0 = b2[3 * k], q1 = b2[3 * k + 1], q2 = b2[3 * k + 2];
    real p = V[6] * p0 + V[7] * p1 + V[8] * p2;
    real q = W[6] * q0 + W[7] * q1 + W[8] * q2;
    real flat = (V[0] * p0 + V[1] * p1 + V[2] * p2) * (W[0] * q0 + W[1] * q1 + W[2] * q2) +
                (V[3] * p0 + V[4] * p1 + V[5] * p2) * (W[3] * q0 + W[4] * q1 + W[5] * q2);
    if (k == 0) {
      for (int r = 0; r < 2; ++r) {
        real a = p * q + (r == 0 ? flat : -flat);  // cosine of the angle between the rays
        real l1 = a * q - p;
        real l2 = q - a * p;
        real md = JPO_C(0.01) - JPO_C(0.01) * a * a;
        if (l1 > md && l2 > md) m = 2 * r;
        if (-l1 > md && -l2 > md) m = 2 * r + 1;
      }
      if (m < 0) return -1;
      sg = m < 2 ? JPO_C(1.0) : JPO_C(-1.0);
      st = (m & 1) == 0 ? JPO_C(1.0) : JPO_C(-1.0);
    } else {
      real a = p * q + sg * flat;
      real md = JPO_C(0.01) - JPO_C(0.01) * a * a;
      if (!(st * (a * q - p) > md && st * (q - a * p) > md)) return -1;
    }
  }
  return m;
}

// PoseLib's cheirality test for unit bearings b1 (camera a) and b2 (camera b): both depths of the
// point they triangulate to are above 0.01.
JPO_FN int jpo_cheirality(JPO_P const real* P, real b10, real b11, real b12, real b20, real b21, real b22) {
  real r0 = P[0] * b10 + P[1] * b11 + P[2] * b12;
  real r1 = P[3] * b10 + P[4] * b11 + P[5] * b12;
  real r2 = P[6] * b10 + P[7] * b11 + P[8] * b12;
  real a = -(r0 * b20 + r1 * b21 + r2 * b22);
  real bb1 = -(r0 * P[9] + r1 * P[10] + r2 * P[11]);
  real bb2 = b20 * P[9] + b21 * P[10] + b22 * P[11];
  real l1 = bb1 - a * bb2;
  real l2 = -a * bb1 + bb2;
  real md = JPO_C(0.01) * (JPO_C(1.0) - a * a);
  return (l1 > md && l2 > md) ? 1 : 0;
}

// Sampson error of the pairs pts[off + 4 i ..] against the relative pose P (12) and its essential
// matrix E (9); a pair within the threshold that fails cheirality counts as an outlier (as PoseLib).
JPO_FN real jpo_score_rel_e(JPO_P const real* P, JPO_P const real* E, JPO_PTS pts, jpo_u32 off, jpo_u32 n,
                            real inv_sq_thr, real bound, jpo_u32 start, jpo_u32 pre_k, jpo_u32 pre_min) {
  real score = JPO_C(0.0);
  jpo_u32 inl = 0U;
  real sq_thr = JPO_C(1.0) / inv_sq_thr;
  real e0 = E[0], e1 = E[1], e2 = E[2], e3 = E[3], e4 = E[4], e5 = E[5], e6 = E[6], e7 = E[7], e8 = E[8];
  for (jpo_u32 i = 0; i < n; ++i) {
    jpo_u32 pi = start + i;
    if (pi >= n) pi -= n;
    jpo_u32 o = off + JPO_REL_STRIDE * pi;
    real x1 = pts[o], y1 = pts[o + 1], x2 = pts[o + 2], y2 = pts[o + 3];
    real a0 = e0 * x1 + e1 * y1 + e2;
    real a1 = e3 * x1 + e4 * y1 + e5;
    real a2 = e6 * x1 + e7 * y1 + e8;
    real b0 = e0 * x2 + e3 * y2 + e6;
    real b1 = e1 * x2 + e4 * y2 + e7;
    real Cc = x2 * a0 + y2 * a1 + a2;
    real c2 = Cc * Cc;
    real den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
    real add = JPO_C(1.0);  // NaN counts as an outlier
    if (c2 < den) {
      real i1 = JPO_RSQRT(x1 * x1 + y1 * y1 + JPO_C(1.0));
      real i2 = JPO_RSQRT(x2 * x2 + y2 * y2 + JPO_C(1.0));
      if (jpo_cheirality(P, x1 * i1, y1 * i1, i1, x2 * i2, y2 * i2, i2) != 0) {
        add = c2 / den;
        inl += 1U;
      }
    }
    score += add;
    if ((i & 15U) == 15U) {
      if (score > bound) break;
      if (i + 1U == pre_k && inl < pre_min) return JPO_BIG;
    }
  }
  return score;
}

// Reprojection error on the normalized image plane of pts[off + 5 i ..] against the pose P (12).
JPO_FN real jpo_score_abs(JPO_P const real* P, JPO_PTS pts, jpo_u32 off, jpo_u32 n, real inv_sq_thr, real bound,
                          jpo_u32 start, jpo_u32 pre_k, jpo_u32 pre_min) {
  real score = JPO_C(0.0);
  jpo_u32 inl = 0U;
  real sq_thr = JPO_C(1.0) / inv_sq_thr;
  real r0 = P[0], r1 = P[1], r2 = P[2], r3 = P[3], r4 = P[4], r5 = P[5], r6 = P[6], r7 = P[7], r8 = P[8];
  real t0 = P[9], t1 = P[10], t2 = P[11];
  for (jpo_u32 i = 0; i < n; ++i) {
    jpo_u32 pi = start + i;
    if (pi >= n) pi -= n;
    jpo_u32 o = off + JPO_ABS_STRIDE * pi;
    real X = pts[o + 2], Y = pts[o + 3], Z = pts[o + 4];
    real z0 = r0 * X + r1 * Y + r2 * Z + t0;
    real z1 = r3 * X + r4 * Y + r5 * Z + t1;
    real z2 = r6 * X + r7 * Y + r8 * Z + t2;
    real e2 = JPO_C(1.0);
    if (z2 > JPO_C(0.0)) {
      real d0 = z0 - z2 * pts[o];
      real d1 = z1 - z2 * pts[o + 1];
      real num = d0 * d0 + d1 * d1;
      real den = z2 * z2 * sq_thr;
      if (num < den) {
        e2 = num / den;
        inl += 1U;
      }
    }
    score += e2;
    if ((i & 15U) == 15U) {
      if (score > bound) break;
      if (i + 1U == pre_k && inl < pre_min) return JPO_BIG;
    }
  }
  return score;
}

// ---------------------------------------------------------------------------------------------------
// One hypothesis: the sample of (seed, problem, iter), solved, each solution scored. Returns the best
// score and writes the index of that solution (-1: none). A model is always a pose: 12 values.

JPO_FN void jpo_rel_sample(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter,
                           JPO_P real* b1, JPO_P real* b2) {
  jpo_u32 idx[5];
  jpo_sample(jpo_sample_base(seed, problem, iter), n, 5, idx);
  for (int k = 0; k < 5; ++k) {
    jpo_u32 o = off + JPO_REL_STRIDE * idx[k];
    real x1 = pts[o], y1 = pts[o + 1], x2 = pts[o + 2], y2 = pts[o + 3];
    real i1 = JPO_RSQRT(x1 * x1 + y1 * y1 + JPO_C(1.0));
    real i2 = JPO_RSQRT(x2 * x2 + y2 * y2 + JPO_C(1.0));
    b1[3 * k] = x1 * i1;
    b1[3 * k + 1] = y1 * i1;
    b1[3 * k + 2] = i1;
    b2[3 * k] = x2 * i2;
    b2[3 * k + 1] = y2 * i2;
    b2[3 * k + 2] = i2;
  }
}

// E and its frames at x, y, z; returns the motion with the five sample points in front, or -1.
JPO_FN int jpo_rel_solution(JPO_P const real* N, JPO_P const real* xyz, JPO_P const real* b1,
                            JPO_P const real* b2, JPO_P real* E, JPO_P real* W, JPO_P real* V) {
  if (jpo_5pt_essential(N, xyz, E) == 0) return -1;
  jpo_essential_frames(E, W, V);
  return jpo_front_motion(W, V, b1, b2);
}

// Solves the sample, keeps the solutions with the five points in front of the cameras, and polishes and
// scores those. The solutions are gathered first: the threads of a SIMD group keep different ones, and
// scoring is what they should do together.
JPO_FN real jpo_rel_hypothesis(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter,
                               real inv_sq_thr, real bound, jpo_u32 pre_k, jpo_u32 pre_min, JPO_P int* best_sol) {
  // Warp/group-uniform start offset (32-hypothesis groups) for coalesced GPU point reads.
  jpo_u32 start = jpo_hash(jpo_sample_base(seed, problem, iter & ~31U) ^ 0x5bd1e995U) % n;
  best_sol[0] = -1;
  real b1[15], b2[15];
  real N[36], A[60];
  real kept[30];
  int kept_root[10];
  int n_kept = 0;
  jpo_rel_sample(pts, off, n, seed, problem, iter, b1, b2);
  {
    real c[11], fz[11], svec[30];
    int cell[10], passed[17];
    if (jpo_5pt_setup(b1, b2, N, A, c) == 0) return JPO_BIG;
    if (jpo_sturm_sequence(c, fz, svec) == 0) return JPO_BIG;
    int n_roots = jpo_root_cells(svec, cell, passed);
    for (int k = 0; k < n_roots; ++k) {
      real z, xyz[3], E[9], W[9], V[9];
      if (jpo_root(fz, svec, k, cell[k], passed[cell[k]], passed[cell[k] + 1], &z) == 0) continue;
      if (jpo_5pt_xy(A, z, xyz) == 0) continue;
      if (jpo_rel_solution(N, xyz, b1, b2, E, W, V) < 0) continue;
      for (int i = 0; i < 3; ++i) kept[3 * n_kept + i] = xyz[i];
      kept_root[n_kept] = k;
      n_kept += 1;
    }
  }
  real best = JPO_BIG;
  for (int s = 0; s < n_kept; ++s) {
    real xyz[3], E[9], W[9], V[9], P[12];
    for (int i = 0; i < 3; ++i) xyz[i] = kept[3 * s + i];
    jpo_5pt_polish(A, xyz);
    int m = jpo_rel_solution(N, xyz, b1, b2, E, W, V);
    if (m < 0) continue;
    jpo_motion(W, V, m, P);
    real sc = jpo_score_rel_e(P, E, pts, off, n, inv_sq_thr, best < bound ? best : bound, start, pre_k, pre_min);
    if (sc < best) {
      best = sc;
      best_sol[0] = 4 * kept_root[s] + m;
    }
  }
  return best;
}

// The model of a hypothesis, solved again: 12 values. Returns 0 if the solution does not exist.
JPO_FN int jpo_rel_model(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter, int sol,
                         JPO_P real* model) {
  real b1[15], b2[15];
  real N[36], A[60], c[11], fz[11], svec[30];
  int cell[10], passed[17];
  jpo_rel_sample(pts, off, n, seed, problem, iter, b1, b2);
  if (sol < 0 || jpo_5pt_setup(b1, b2, N, A, c) == 0) return 0;
  if (jpo_sturm_sequence(c, fz, svec) == 0) return 0;
  int n_roots = jpo_root_cells(svec, cell, passed);
  int k = sol / 4;
  if (k >= n_roots) return 0;
  real z, xyz[3], E[9], W[9], V[9];
  if (jpo_root(fz, svec, k, cell[k], passed[cell[k]], passed[cell[k] + 1], &z) == 0) return 0;
  if (jpo_5pt_xy(A, z, xyz) == 0) return 0;
  jpo_5pt_polish(A, xyz);
  if (jpo_5pt_essential(N, xyz, E) == 0) return 0;
  jpo_essential_frames(E, W, V);
  jpo_motion(W, V, sol - 4 * k, model);
  return 1;
}

JPO_FN void jpo_abs_sample(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter,
                           JPO_P real* xs, JPO_P real* Xs) {
  jpo_u32 idx[5];
  jpo_sample(jpo_sample_base(seed, problem, iter), n, 3, idx);
  for (int k = 0; k < 3; ++k) {
    jpo_u32 o = off + JPO_ABS_STRIDE * idx[k];
    real x = pts[o], y = pts[o + 1];
    real inv = JPO_RSQRT(x * x + y * y + JPO_C(1.0));
    xs[3 * k] = x * inv;
    xs[3 * k + 1] = y * inv;
    xs[3 * k + 2] = inv;
    Xs[3 * k] = pts[o + 2];
    Xs[3 * k + 1] = pts[o + 3];
    Xs[3 * k + 2] = pts[o + 4];
  }
}

JPO_FN real jpo_abs_hypothesis(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter,
                               real inv_sq_thr, real bound, jpo_u32 pre_k, jpo_u32 pre_min, JPO_P int* best_sol) {
  jpo_u32 start = jpo_hash(jpo_sample_base(seed, problem, iter & ~31U) ^ 0x5bd1e995U) % n;
  real xs[9], Xs[9];
  real P[12 * JPO_MAX_P];
  jpo_abs_sample(pts, off, n, seed, problem, iter, xs, Xs);
  int ns = jpo_p3p(xs, Xs, P);
  real best = JPO_BIG;
  best_sol[0] = -1;
  for (int s = 0; s < ns; ++s) {
    real Ps[12];
    for (int i = 0; i < 12; ++i) Ps[i] = P[12 * s + i];
    real sc = jpo_score_abs(Ps, pts, off, n, inv_sq_thr, best < bound ? best : bound, start, pre_k, pre_min);
    if (sc < best) {
      best = sc;
      best_sol[0] = s;
    }
  }
  return best;
}

JPO_FN int jpo_abs_model(JPO_PTS pts, jpo_u32 off, jpo_u32 n, jpo_u32 seed, jpo_u32 problem, jpo_u32 iter, int sol,
                         JPO_P real* model) {
  real xs[9], Xs[9];
  real P[12 * JPO_MAX_P];
  jpo_abs_sample(pts, off, n, seed, problem, iter, xs, Xs);
  int ns = jpo_p3p(xs, Xs, P);
  if (sol < 0 || sol >= ns) return 0;
  for (int i = 0; i < 12; ++i) model[i] = P[12 * sol + i];
  return 1;
}
