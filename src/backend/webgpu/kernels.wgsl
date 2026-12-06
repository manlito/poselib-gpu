// The kernels in WGSL: a port of src/kernels/kernels.inc (real = f32) with fused workgroup
// min-reduction entry points (round_rel @ 64 threads, round_abs @ 256 threads). The host reduces the
// few block winners per item and solves the winning hypothesis once for its model.
//
// The solvers are ported from PoseLib (https://github.com/PoseLib/PoseLib), BSD-3-Clause:
//   Copyright (c) 2020, Viktor Larsson. All rights reserved.
//   relpose_5pt (Nister's five-point method), p3p (Ding et al., authors Yaqing Ding and Mark Shachkov),
//   the Sturm bracketing of misc/sturm.h and the cubic of misc/univariate.cc.
// See LICENSE.PoseLib for the full notice.

const JPO_TOL: f32 = 1.0e-6;
const JPO_STURM_DEPTH: i32 = 36;
const JPO_STURM_STACK: i32 = 12;

const JPO_MAX_E: i32 = 10;
const JPO_MAX_P: i32 = 4;
const JPO_REL_STRIDE: u32 = 4u;
const JPO_ABS_STRIDE: u32 = 5u;
const JPO_BIG: f32 = 3.0e38;
const JPO_POLISH_STEPS: i32 = 2;

const JPO_M2 = array<i32, 16>(0, 1, 2, 3, 1, 4, 5, 6, 2, 5, 7, 8, 3, 6, 8, 9);
const JPO_M3 = array<i32, 40>(0, 2, 4, 5, 2, 3, 8, 9, 4, 8, 10, 11, 5, 9, 11, 12, 3, 1, 6, 7,
                              8, 6, 13, 14, 9, 7, 14, 15, 10, 13, 16, 17, 11, 14, 17, 18, 12, 15, 18, 19);

struct JpoItem {
  first: u32,
  n: u32,
  problem: u32,
  iter0: u32,
  count: u32,
  inv_sq_thr: f32,
  bound: f32,
  pre_k: u32,
  pre_min: u32,
  pad: u32,
}

struct JpoParams {
  seed: u32,
  blocks_per_item: u32,
  n_items: u32,
  pts_base: u32,
}

struct JpoBlockBest {
  score: f32,
  h: u32,
  sol: i32,
  pad: u32,
}

@group(0) @binding(0) var<storage, read> pts: array<f32>;
@group(0) @binding(1) var<storage, read> items: array<JpoItem>;
@group(0) @binding(2) var<storage, read_write> blocks: array<JpoBlockBest>;
@group(0) @binding(3) var<uniform> prm: JpoParams;

var<workgroup> wg_score: array<f32, 256>;
var<workgroup> wg_h: array<u32, 256>;
var<workgroup> wg_sol: array<i32, 256>;

fn jpo_cbrt(x: f32) -> f32 {
  let r = pow(abs(x), 1.0 / 3.0);
  if (x < 0.0) {
    return -r;
  }
  return r;
}

// ---------------------------------------------------------------------------------------------------
// Sampler. Counter based: the sample of (seed, problem, iteration) is the same on every backend.

fn jpo_hash(x_in: u32) -> u32 {
  var x = x_in;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn jpo_sample_base(seed: u32, problem: u32, iter: u32) -> u32 {
  var h = jpo_hash(seed + 0x9e3779b9u);
  h = jpo_hash(h ^ problem);
  h = jpo_hash(h ^ iter);
  return h;
}

fn jpo_sample(base: u32, n: u32, m: i32, idx: ptr<function, array<u32, 5>>) {
  for (var k = 0; k < m; k++) {
    var v = jpo_hash(base + u32(k + 1) * 0x9e3779b9u) % n;
    for (var t = 0; t < m; t++) {
      var clash = 0;
      for (var j = 0; j < k; j++) {
        if ((*idx)[j] == v) {
          clash = 1;
        }
      }
      if (clash == 0) {
        break;
      }
      v = (v + 1u) % n;
    }
    (*idx)[k] = v;
  }
}

// ---------------------------------------------------------------------------------------------------
// Real roots of a polynomial of degree 10 by Sturm bracketing + safeguarded Newton-bisection.

fn jpo_polyval10(f: ptr<function, array<f32, 11>>, x: f32) -> f32 {
  var fx = x + (*f)[9];
  for (var i = 8; i >= 0; i--) {
    fx = x * fx + (*f)[i];
  }
  return fx;
}

fn jpo_signchanges(svec: ptr<function, array<f32, 30>>, x: f32) -> i32 {
  var f2 = (*svec)[29];
  var f1 = (*svec)[27] + x * (*svec)[28];
  var neg_prev = select(0, 1, f1 < 0.0);
  var count = select(0, 1, select(0, 1, f2 < 0.0) != neg_prev);
  for (var i = 8; i >= 0; i--) {
    let f0 = ((*svec)[3 * i] + x * (*svec)[3 * i + 1]) * f1 + (*svec)[3 * i + 2] * f2;
    let neg = select(0, 1, f0 < 0.0);
    if (neg != neg_prev) {
      count += 1;
    }
    neg_prev = neg;
    f2 = f1;
    f1 = f0;
  }
  return count;
}

fn jpo_ridders_newton(fvec: ptr<function, array<f32, 11>>, a_in: f32, b_in: f32, root: ptr<function, f32>) -> i32 {
  var a = a_in;
  var b = b_in;
  var fa = jpo_polyval10(fvec, a);
  var fb = jpo_polyval10(fvec, b);
  if ((fa < 0.0) == (fb < 0.0)) {
    return 0;
  }
  var x = (a + b) * 0.5;
  var dx_old = b - a;
  var dx = dx_old;
  for (var iter = 0; iter < 64; iter++) {
    var fx = x + (*fvec)[9];
    var fpx = 1.0;
    for (var i = 8; i >= 0; i--) {
      fpx = x * fpx + fx;
      fx = x * fx + (*fvec)[i];
    }
    let xtol = JPO_TOL * (1.0 + abs(x));
    if (fx == 0.0 || (b - a) < xtol) {
      break;
    }
    if ((fx < 0.0) == (fa < 0.0)) {
      a = x;
      fa = fx;
    } else {
      b = x;
      fb = fx;
    }
    var step = JPO_BIG;
    if (abs(fpx) > 0.0) {
      step = fx / fpx;
    }
    let nx = x - step;
    if (nx > a && nx < b && abs(2.0 * fx) < abs(dx_old * fpx) && abs(step) < JPO_BIG) {
      dx_old = dx;
      dx = abs(step);
      x = nx;
      if (dx < xtol) {
        break;
      }
    } else {
      dx_old = dx;
      dx = (b - a) * 0.5;
      x = a + dx;
    }
  }
  *root = x;
  return 1;
}

fn jpo_sturm10(coeffs: ptr<function, array<f32, 11>>, roots: ptr<function, array<f32, 10>>) -> i32 {
  if ((*coeffs)[10] == 0.0) {
    return 0;
  }
  var fvec: array<f32, 11>;
  var svec: array<f32, 30>;
  let c_inv = 1.0 / (*coeffs)[10];
  for (var i = 0; i < 10; i++) {
    fvec[i] = (*coeffs)[i] * c_inv;
  }
  fvec[10] = 1.0;

  {
    var f: array<f32, 30>;
    for (var i = 0; i < 11; i++) {
      f[i] = fvec[i];
    }
    for (var i = 0; i < 9; i++) {
      f[11 + i] = fvec[i + 1] * (f32(i + 1) / 10.0);
    }
    f[20] = 1.0;
    var o1 = 0;
    var o2 = 11;
    var o3 = 21;
    for (var i = 0; i < 9; i++) {
      let q1 = f[o1 + 10 - i] * f[o2 + 9 - i];
      let q0 = f[o1 + 9 - i] * f[o2 + 9 - i] - f[o1 + 10 - i] * f[o2 + 8 - i];
      f[o3] = f[o1] - q0 * f[o2];
      for (var j = 1; j < 9 - i; j++) {
        f[o3 + j] = f[o1 + j] - q1 * f[o2 + j - 1] - q0 * f[o2 + j];
      }
      let c = -abs(f[o3 + 8 - i]);
      let ci = 1.0 / c;
      for (var j = 0; j < 9 - i; j++) {
        f[o3 + j] = f[o3 + j] * ci;
      }
      let tmp = o1;
      o1 = o2;
      o2 = o3;
      o3 = tmp;
      svec[3 * i] = q0;
      svec[3 * i + 1] = q1;
      svec[3 * i + 2] = c;
    }
    svec[27] = f[o1];
    svec[28] = f[o1 + 1];
    svec[29] = f[o2];
  }

  var r0 = 0.0;
  for (var i = 0; i < 10; i++) {
    let v = abs(fvec[i]);
    if (v > r0) {
      r0 = v;
    }
  }
  r0 = r0 + 1.0;
  if (!(r0 < JPO_BIG)) {
    return 0;
  }

  let sa0 = jpo_signchanges(&svec, -r0);
  let sb0 = jpo_signchanges(&svec, r0);
  if (sa0 - sb0 <= 0) {
    return 0;
  }

  var sta: array<f32, JPO_STURM_STACK>;
  var stb: array<f32, JPO_STURM_STACK>;
  var stsa: array<i32, JPO_STURM_STACK>;
  var stsb: array<i32, JPO_STURM_STACK>;
  var stdp: array<i32, JPO_STURM_STACK>;
  sta[0] = -r0;
  stb[0] = r0;
  stsa[0] = sa0;
  stsb[0] = sb0;
  stdp[0] = 0;
  var sp = 1;
  var n_roots = 0;
  for (var guard = 0; guard < 20 * (JPO_STURM_DEPTH + 2) && sp > 0 && n_roots < 10; guard++) {
    sp -= 1;
    let a = sta[sp];
    let b = stb[sp];
    let sa = stsa[sp];
    let sb = stsb[sp];
    let depth = stdp[sp];
    if (depth > JPO_STURM_DEPTH) {
      continue;
    }
    if (b - a < JPO_TOL) {
      (*roots)[n_roots] = b;
      n_roots += 1;
      continue;
    }
    let n_rts = sa - sb;
    if (n_rts > 1) {
      let c = (a + b) * 0.5;
      let sc = jpo_signchanges(&svec, c);
      if (sc > sb && sp < JPO_STURM_STACK) {
        sta[sp] = c;
        stb[sp] = b;
        stsa[sp] = sc;
        stsb[sp] = sb;
        stdp[sp] = depth + 1;
        sp += 1;
      }
      if (sa > sc && sp < JPO_STURM_STACK) {
        sta[sp] = a;
        stb[sp] = c;
        stsa[sp] = sa;
        stsb[sp] = sc;
        stdp[sp] = depth + 1;
        sp += 1;
      }
    } else if (n_rts == 1) {
      var r: f32;
      if (jpo_ridders_newton(&fvec, a, b, &r) != 0) {
        (*roots)[n_roots] = r;
        n_roots += 1;
      }
    }
  }
  return n_roots;
}

// ---------------------------------------------------------------------------------------------------
// Five-point relative pose (Nister).

fn jpo_relpose_5pt(b1: ptr<function, array<f32, 15>>, b2: ptr<function, array<f32, 15>>,
                   E: ptr<function, array<f32, 90>>) -> i32 {
  var V: array<f32, 45>;
  for (var k = 0; k < 5; k++) {
    var col: array<f32, 9>;
    for (var r = 0; r < 3; r++) {
      for (var c = 0; c < 3; c++) {
        col[3 * r + c] = (*b2)[3 * k + r] * (*b1)[3 * k + c];
      }
    }
    for (var j = 0; j < k; j++) {
      var d = 0.0;
      for (var i = j; i < 9; i++) {
        d += V[9 * j + i] * col[i];
      }
      d = d * 2.0;
      for (var i = j; i < 9; i++) {
        col[i] -= d * V[9 * j + i];
      }
    }
    var nrm = 0.0;
    for (var i = k; i < 9; i++) {
      nrm += col[i] * col[i];
    }
    nrm = sqrt(nrm);
    if (!(nrm > 0.0)) {
      return 0;
    }
    V[9 * k + k] = col[k] + select(nrm, -nrm, col[k] < 0.0);
    for (var i = k + 1; i < 9; i++) {
      V[9 * k + i] = col[i];
    }
    var vn = 0.0;
    for (var i = k; i < 9; i++) {
      vn += V[9 * k + i] * V[9 * k + i];
    }
    if (!(vn > 0.0)) {
      return 0;
    }
    vn = inverseSqrt(vn);
    for (var i = k; i < 9; i++) {
      V[9 * k + i] *= vn;
    }
  }
  var N: array<f32, 36>;
  for (var v = 0; v < 4; v++) {
    var q: array<f32, 9>;
    q[5 + v] = 1.0;
    for (var k = 4; k >= 0; k--) {
      var d = 0.0;
      for (var i = k; i < 9; i++) {
        d += V[9 * k + i] * q[i];
      }
      d = d * 2.0;
      for (var i = k; i < 9; i++) {
        q[i] -= d * V[9 * k + i];
      }
    }
    for (var i = 0; i < 9; i++) {
      N[9 * v + i] = q[i];
    }
  }

  // WGSL zero-initializes var arrays automatically; no explicit zero loops needed.
  var C: array<f32, 200>;
  var L: array<f32, 90>;
  for (var i = 0; i < 3; i++) {
    for (var j = i; j < 3; j++) {
      let lo = 10 * (3 * i + j);
      for (var k = 0; k < 3; k++) {
        let n0 = N[3 * i + k];
        let n1 = N[9 + 3 * i + k];
        let n2 = N[18 + 3 * i + k];
        let n3 = N[27 + 3 * i + k];
        let m0 = N[3 * j + k];
        let m1 = N[9 + 3 * j + k];
        let m2 = N[18 + 3 * j + k];
        let m3 = N[27 + 3 * j + k];
        L[lo + 0] += n0 * m0;
        L[lo + 1] += n0 * m1 + n1 * m0;
        L[lo + 2] += n0 * m2 + n2 * m0;
        L[lo + 3] += n0 * m3 + n3 * m0;
        L[lo + 4] += n1 * m1;
        L[lo + 5] += n1 * m2 + n2 * m1;
        L[lo + 6] += n1 * m3 + n3 * m1;
        L[lo + 7] += n2 * m2;
        L[lo + 8] += n2 * m3 + n3 * m2;
        L[lo + 9] += n3 * m3;
      }
    }
  }
  for (var m = 0; m < 10; m++) {
    let tr = 0.5 * (L[m] + L[40 + m] + L[80 + m]);
    L[m] -= tr;
    L[40 + m] -= tr;
    L[80 + m] -= tr;
    L[30 + m] = L[10 + m];
    L[60 + m] = L[20 + m];
    L[70 + m] = L[50 + m];
  }
  for (var i = 0; i < 3; i++) {
    for (var j = 0; j < 3; j++) {
      let row = 20 * (3 * i + j);
      for (var k = 0; k < 3; k++) {
        for (var m = 0; m < 10; m++) {
          let lm = L[10 * (3 * i + k) + m];
          for (var b = 0; b < 4; b++) {
            C[row + JPO_M3[4 * m + b]] += lm * N[9 * b + 3 * k + j];
          }
        }
      }
    }
  }
  for (var t = 0; t < 3; t++) {
    let c1 = (t + 1) % 3;
    let c2 = (t + 2) % 3;
    var minor: array<f32, 10>;
    for (var a = 0; a < 4; a++) {
      for (var b = 0; b < 4; b++) {
        minor[JPO_M2[4 * a + b]] += N[9 * a + 3 + c1] * N[9 * b + 6 + c2] - N[9 * a + 3 + c2] * N[9 * b + 6 + c1];
      }
    }
    for (var m = 0; m < 10; m++) {
      for (var b = 0; b < 4; b++) {
        C[180 + JPO_M3[4 * m + b]] += minor[m] * N[9 * b + t];
      }
    }
  }

  // Forward Gaussian elimination on columns 0..9, then back-substitution on columns 10..19 only.
  for (var col = 0; col < 10; col++) {
    var piv = col;
    var best = abs(C[20 * col + col]);
    for (var r = col + 1; r < 10; r++) {
      let v = abs(C[20 * r + col]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (!(best > 0.0)) {
      return 0;
    }
    if (piv != col) {
      for (var c = col; c < 20; c++) {
        let tmp = C[20 * col + c];
        C[20 * col + c] = C[20 * piv + c];
        C[20 * piv + c] = tmp;
      }
    }
    let inv = 1.0 / C[20 * col + col];
    for (var c = col + 1; c < 20; c++) {
      C[20 * col + c] *= inv;
    }
    for (var r = col + 1; r < 10; r++) {
      let f = C[20 * r + col];
      if (f != 0.0) {
        for (var c = col + 1; c < 20; c++) {
          C[20 * r + c] -= f * C[20 * col + c];
        }
      }
    }
  }
  for (var col = 9; col > 0; col--) {
    for (var r = 0; r < col; r++) {
      let f = C[20 * r + col];
      if (f != 0.0) {
        for (var c = 10; c < 20; c++) {
          C[20 * r + c] -= f * C[20 * col + c];
        }
      }
    }
  }

  var P: array<f32, 12>;
  var Q: array<f32, 12>;
  var R: array<f32, 15>;
  for (var i = 0; i < 3; i++) {
    let ra = 20 * (4 + 2 * i) + 10;
    let rb = 20 * (5 + 2 * i) + 10;
    P[4 * i + 0] = C[ra + 2];
    P[4 * i + 1] = C[ra + 1] - C[rb + 2];
    P[4 * i + 2] = C[ra + 0] - C[rb + 1];
    P[4 * i + 3] = -C[rb + 0];
    Q[4 * i + 0] = C[ra + 5];
    Q[4 * i + 1] = C[ra + 4] - C[rb + 5];
    Q[4 * i + 2] = C[ra + 3] - C[rb + 4];
    Q[4 * i + 3] = -C[rb + 3];
    R[5 * i + 0] = C[ra + 9];
    R[5 * i + 1] = C[ra + 8] - C[rb + 9];
    R[5 * i + 2] = C[ra + 7] - C[rb + 8];
    R[5 * i + 3] = C[ra + 6] - C[rb + 7];
    R[5 * i + 4] = -C[rb + 6];
  }
  // Keep Pc copy to work around Apple Metal compiler bug on macOS 26 / M5 Pro through Dawn.
  var Pc = P;
  var c: array<f32, 11>;
  for (var t = 0; t < 3; t++) {
    let j = (t + 1) % 3;
    let k = (t + 2) % 3;
    var mnr: array<f32, 8>;
    for (var a = 0; a < 4; a++) {
      for (var b = 0; b < 5; b++) {
        mnr[a + b] += Q[4 * j + a] * R[5 * k + b] - Q[4 * k + a] * R[5 * j + b];
      }
    }
    for (var a = 0; a < 4; a++) {
      for (var d = 0; d < 8; d++) {
        c[a + d] += Pc[4 * t + a] * mnr[d];
      }
    }
  }

  var roots: array<f32, 10>;
  let n_roots = jpo_sturm10(&c, &roots);

  var n_sols = 0;
  for (var s = 0; s < n_roots; s++) {
    var z = roots[s];
    var bx: array<f32, 3>;
    var by: array<f32, 3>;
    var bb: array<f32, 3>;
    for (var i = 0; i < 3; i++) {
      bx[i] = ((P[4 * i + 3] * z + P[4 * i + 2]) * z + P[4 * i + 1]) * z + P[4 * i + 0];
      by[i] = ((Q[4 * i + 3] * z + Q[4 * i + 2]) * z + Q[4 * i + 1]) * z + Q[4 * i + 0];
      bb[i] = (((R[5 * i + 4] * z + R[5 * i + 3]) * z + R[5 * i + 2]) * z + R[5 * i + 1]) * z + R[5 * i + 0];
    }
    var i0 = 0;
    var i1 = 1;
    var det = bx[0] * by[1] - bx[1] * by[0];
    let d02 = bx[0] * by[2] - bx[2] * by[0];
    let d12 = bx[1] * by[2] - bx[2] * by[1];
    if (abs(d02) > abs(det)) {
      det = d02;
      i0 = 0;
      i1 = 2;
    }
    if (abs(d12) > abs(det)) {
      det = d12;
      i0 = 1;
      i1 = 2;
    }
    if (!(abs(det) > 0.0)) {
      continue;
    }
    var x = (-bb[i0] * by[i1] + bb[i1] * by[i0]) / det;
    var y = (-bx[i0] * bb[i1] + bx[i1] * bb[i0]) / det;

    // Sparse scalarized Gauss-Newton polish.
    for (var it = 0; it < JPO_POLISH_STEPS; it++) {
      let xx = x * x;
      let yy = y * y;
      let zz = z * z;
      let xy = x * y;
      let xz = x * z;
      let yz = y * z;
      var lhs_m = array<f32, 10>(xx * x, yy * y, xx * y, x * yy, xx * z, xx, yy * z, yy, xy * z, xy);
      var lhs_gx = array<f32, 10>(3.0 * xx, 0.0, 2.0 * xy, yy, 2.0 * xz, 2.0 * x, 0.0, 0.0, yz, y);
      var lhs_gy = array<f32, 10>(0.0, 3.0 * yy, xx, 2.0 * xy, 0.0, 0.0, 2.0 * yz, 2.0 * y, xz, x);
      var lhs_gz = array<f32, 10>(0.0, 0.0, 0.0, 0.0, xx, 0.0, yy, 0.0, xy, 0.0);
      let m10 = x * zz;
      let m13 = y * zz;
      let m16 = zz * z;
      let g10z = 2.0 * xz;
      let g13z = 2.0 * yz;
      let g16z = 3.0 * zz;
      let g17z = 2.0 * z;
      var a00 = 0.0;
      var a01 = 0.0;
      var a02 = 0.0;
      var a11 = 0.0;
      var a12 = 0.0;
      var a22 = 0.0;
      var g0 = 0.0;
      var g1 = 0.0;
      var g2 = 0.0;
      for (var r = 0; r < 10; r++) {
        let ro = 20 * r + 10;
        let c0 = C[ro];
        let c1 = C[ro + 1];
        let c2 = C[ro + 2];
        let c3 = C[ro + 3];
        let c4 = C[ro + 4];
        let c5 = C[ro + 5];
        let c6 = C[ro + 6];
        let c7 = C[ro + 7];
        let c8 = C[ro + 8];
        let c9 = C[ro + 9];
        let f = lhs_m[r] + c0 * m10 + c1 * xz + c2 * x + c3 * m13 + c4 * yz + c5 * y + c6 * m16 + c7 * zz + c8 * z + c9;
        let fx = lhs_gx[r] + c0 * zz + c1 * z + c2;
        let fy = lhs_gy[r] + c3 * zz + c4 * z + c5;
        let fz = lhs_gz[r] + c0 * g10z + c1 * x + c3 * g13z + c4 * y + c6 * g16z + c7 * g17z + c8;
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
      let c00 = a11 * a22 - a12 * a12;
      let c01 = a02 * a12 - a01 * a22;
      let c02 = a01 * a12 - a02 * a11;
      let dt = a00 * c00 + a01 * c01 + a02 * c02;
      if (!(abs(dt) > 0.0)) {
        break;
      }
      let c11 = a00 * a22 - a02 * a02;
      let c12 = a01 * a02 - a00 * a12;
      let c22 = a00 * a11 - a01 * a01;
      let idt = 1.0 / dt;
      let dx = (c00 * g0 + c01 * g1 + c02 * g2) * idt;
      let dy = (c01 * g0 + c11 * g1 + c12 * g2) * idt;
      let dz = (c02 * g0 + c12 * g1 + c22 * g2) * idt;
      if (!(abs(dx) + abs(dy) + abs(dz) < JPO_BIG)) {
        break;
      }
      x -= dx;
      y -= dy;
      z -= dz;
    }
    let nrm2 = x * x + y * y + z * z + 1.0;
    if (!(nrm2 < JPO_BIG)) {
      continue;
    }
    let inv = inverseSqrt(nrm2);
    for (var i = 0; i < 9; i++) {
      (*E)[9 * n_sols + i] = (N[i] * x + N[9 + i] * y + N[18 + i] * z + N[27 + i]) * inv;
    }
    n_sols += 1;
  }
  return n_sols;
}

// ---------------------------------------------------------------------------------------------------
// P3P (Ding et al., "Revisiting the P3P Problem").

fn jpo_cubic_single_real(c2: f32, c1: f32, c0: f32, root: ptr<function, f32>) -> i32 {
  let a = c1 - c2 * c2 / 3.0;
  var b = (2.0 * c2 * c2 * c2 - 9.0 * c2 * c1) / 27.0 + c0;
  var c = b * b / 4.0 + a * a * a / 27.0;
  if (c != 0.0) {
    if (c > 0.0) {
      c = sqrt(c);
      b *= -0.5;
      *root = jpo_cbrt(b + c) + jpo_cbrt(b - c) - c2 / 3.0;
      return 1;
    }
    c = 3.0 * b / (2.0 * a) * sqrt(-3.0 / a);
    c = clamp(c, -1.0, 1.0);
    *root = 2.0 * sqrt(-a / 3.0) * cos(acos(c) / 3.0) - c2 / 3.0;
  } else {
    *root = -c2 / 3.0 + select(0.0, 3.0 * b / a, a != 0.0);
  }
  return 0;
}

fn jpo_root2real(b: f32, c: f32, r: ptr<function, array<f32, 2>>) -> i32 {
  let v = b * b - 4.0 * c;
  if (v < -1.0e-12) {
    (*r)[0] = -0.5 * b;
    (*r)[1] = (*r)[0];
    return 0;
  }
  if (v < 0.0) {
    (*r)[0] = -0.5 * b;
    (*r)[1] = -2.0;
    return 1;
  }
  let y = sqrt(v);
  if (b < 0.0) {
    (*r)[0] = 0.5 * (-b + y);
    (*r)[1] = 0.5 * (-b - y);
  } else {
    (*r)[0] = 2.0 * c / (-b + y);
    (*r)[1] = 2.0 * c / (-b - y);
  }
  return 1;
}

fn jpo_p3p(xin: ptr<function, array<f32, 9>>, Xin: ptr<function, array<f32, 9>>,
           P: ptr<function, array<f32, 48>>) -> i32 {
  var x = *xin;
  var X = *Xin;
  var X01 = array<f32, 3>(X[0] - X[3], X[1] - X[4], X[2] - X[5]);
  var X02 = array<f32, 3>(X[0] - X[6], X[1] - X[7], X[2] - X[8]);
  var X12 = array<f32, 3>(X[3] - X[6], X[4] - X[7], X[5] - X[8]);
  var a01 = X01[0] * X01[0] + X01[1] * X01[1] + X01[2] * X01[2];
  var a02 = X02[0] * X02[0] + X02[1] * X02[1] + X02[2] * X02[2];
  var a12 = X12[0] * X12[0] + X12[1] * X12[1] + X12[2] * X12[2];

  if (a01 > a02) {
    if (a01 > a12) {
      for (var i = 0; i < 3; i++) {
        var t = x[i];
        x[i] = x[6 + i];
        x[6 + i] = t;
        t = X[i];
        X[i] = X[6 + i];
        X[6 + i] = t;
        X01[i] = -X12[i];
        X02[i] = -X02[i];
      }
      let t = a01;
      a01 = a12;
      a12 = t;
    }
  } else if (a02 > a12) {
    for (var i = 0; i < 3; i++) {
      var t = x[i];
      x[i] = x[3 + i];
      x[3 + i] = t;
      t = X[i];
      X[i] = X[3 + i];
      X[3 + i] = t;
      X01[i] = -X01[i];
      X02[i] = X12[i];
    }
    let t = a02;
    a02 = a12;
    a12 = t;
  }
  if (!(a12 > 0.0)) {
    return 0;
  }

  let a12d = 1.0 / a12;
  let a = a01 * a12d;
  let b = a02 * a12d;
  let m01 = x[0] * x[3] + x[1] * x[4] + x[2] * x[5];
  let m02 = x[0] * x[6] + x[1] * x[7] + x[2] * x[8];
  let m12 = x[3] * x[6] + x[4] * x[7] + x[5] * x[8];

  let m12sq = -m12 * m12 + 1.0;
  let m02sq = -1.0 + m02 * m02;
  let m01sq = -1.0 + m01 * m01;
  let ab = a * b;
  let bsq = b * b;
  let asq = a * a;
  let m013 = -2.0 + 2.0 * m01 * m02 * m12;
  let bsqm12sq = bsq * m12sq;
  let asqm12sq = asq * m12sq;
  let abm12sq = 2.0 * ab * m12sq;

  let k3_inv = 1.0 / (bsqm12sq + b * m02sq);
  let k2 = k3_inv * ((-1.0 + a) * m02sq + abm12sq + bsqm12sq + b * m013);
  let k1 = k3_inv * (asqm12sq + abm12sq + a * m013 + (-1.0 + b) * m01sq);
  let k0 = k3_inv * (asqm12sq + a * m01sq);
  if (!(abs(k2) < JPO_BIG) || !(abs(k1) < JPO_BIG) || !(abs(k0) < JPO_BIG)) {
    return 0;
  }

  var s: f32;
  let G = jpo_cubic_single_real(k2, k1, k0, &s);

  var Cm: array<f32, 9>;
  Cm[0] = -a + s * (1.0 - b);
  Cm[1] = -m02 * s;
  Cm[2] = a * m12 + b * m12 * s;
  Cm[3] = Cm[1];
  Cm[4] = s + 1.0;
  Cm[5] = -m01;
  Cm[6] = Cm[2];
  Cm[7] = Cm[5];
  Cm[8] = -a - b * s + 1.0;

  var pq: array<f32, 6>;
  {
    var adj: array<f32, 9>;
    adj[0] = -(Cm[4] * Cm[8] - Cm[5] * Cm[7]);
    adj[1] = -(Cm[2] * Cm[7] - Cm[1] * Cm[8]);
    adj[2] = -(Cm[1] * Cm[5] - Cm[2] * Cm[4]);
    adj[3] = -(Cm[5] * Cm[6] - Cm[3] * Cm[8]);
    adj[4] = -(Cm[0] * Cm[8] - Cm[2] * Cm[6]);
    adj[5] = -(Cm[2] * Cm[3] - Cm[0] * Cm[5]);
    adj[6] = -(Cm[3] * Cm[7] - Cm[4] * Cm[6]);
    adj[7] = -(Cm[1] * Cm[6] - Cm[0] * Cm[7]);
    adj[8] = -(Cm[0] * Cm[4] - Cm[1] * Cm[3]);
    var col = 2;
    if (adj[0] > adj[4]) {
      if (adj[0] > adj[8]) {
        col = 0;
      }
    } else if (adj[4] > adj[8]) {
      col = 1;
    }
    let dd = adj[4 * col];
    if (!(dd > 0.0)) {
      return 0;
    }
    let inv = inverseSqrt(dd);
    let v0 = adj[col] * inv;
    let v1 = adj[3 + col] * inv;
    let v2 = adj[6 + col] * inv;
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

  var XX: array<f32, 9>;
  {
    let cr0 = X01[1] * X02[2] - X01[2] * X02[1];
    let cr1 = X01[2] * X02[0] - X01[0] * X02[2];
    let cr2 = X01[0] * X02[1] - X01[1] * X02[0];
    let m0 = X01[0]; let m1 = X02[0]; let m2 = cr0;
    let m3 = X01[1]; let m4 = X02[1]; let m5 = cr1;
    let m6 = X01[2]; let m7 = X02[2]; let m8 = cr2;
    let det = m0 * (m4 * m8 - m5 * m7) - m1 * (m3 * m8 - m5 * m6) + m2 * (m3 * m7 - m4 * m6);
    if (!(abs(det) > 0.0)) {
      return 0;
    }
    let id = 1.0 / det;
    XX[0] = (m4 * m8 - m5 * m7) * id;
    XX[1] = (m2 * m7 - m1 * m8) * id;
    XX[2] = (m1 * m5 - m2 * m4) * id;
    XX[3] = (m5 * m6 - m3 * m8) * id;
    XX[4] = (m0 * m8 - m2 * m6) * id;
    XX[5] = (m2 * m3 - m0 * m5) * id;
    XX[6] = (m3 * m7 - m4 * m6) * id;
    XX[7] = (m1 * m6 - m0 * m7) * id;
    XX[8] = (m0 * m4 - m1 * m3) * id;
  }

  var n_sols = 0;
  for (var i = 0; i < 2; i++) {
    let p0 = pq[3 * i];
    let p1 = pq[3 * i + 1];
    let p2 = pq[3 * i + 2];
    let switch_12 = abs(p0) <= abs(p1);
    var w0: f32;
    var w1: f32;
    var cb: f32;
    var cc: f32;
    if (switch_12) {
      w0 = -p0 / p1;
      w1 = -p2 / p1;
      let ca = 1.0 / (w1 * w1 - b);
      cb = 2.0 * (b * m12 - m02 * w1 + w0 * w1) * ca;
      cc = (w0 * w0 - 2.0 * m02 * w0 - b + 1.0) * ca;
    } else {
      w0 = -p1 / p0;
      w1 = -p2 / p0;
      let ca = 1.0 / (-a * w1 * w1 + 2.0 * a * m12 * w1 - a + 1.0);
      cb = 2.0 * (a * m12 * w0 - m01 - a * w0 * w1) * ca;
      cc = (1.0 - a * w0 * w0) * ca;
    }
    var taus: array<f32, 2>;
    if (jpo_root2real(cb, cc, &taus) == 0) {
      continue;
    }
    for (var ti = 0; ti < 2; ti++) {
      let tau = taus[ti];
      if (!(tau > 0.0)) {
        continue;
      }
      var d0: f32;
      var d1: f32;
      var d2: f32;
      if (switch_12) {
        d2 = sqrt(a12 / (tau * (tau - 2.0 * m12) + 1.0));
        d1 = tau * d2;
        d0 = w0 * d2 + w1 * d1;
        if (!(d0 >= 0.0)) {
          continue;
        }
      } else {
        d0 = sqrt(a01 / (tau * (tau - 2.0 * m01) + 1.0));
        d1 = tau * d0;
        d2 = w0 * d0 + w1 * d1;
        if (!(d2 >= 0.0)) {
          continue;
        }
      }
      for (var iter = 0; iter < 5; iter++) {
        let r1 = d0 * d0 - 2.0 * d0 * d1 * m01 + d1 * d1 - a01;
        let r2 = d0 * d0 - 2.0 * d0 * d2 * m02 + d2 * d2 - a02;
        let r3 = d1 * d1 - 2.0 * d1 * d2 * m12 + d2 * d2 - a12;
        if (abs(r1) + abs(r2) + abs(r3) < JPO_TOL) {
          break;
        }
        let x11 = d0 - d1 * m01;
        let x12 = d1 - d0 * m01;
        let x21 = d0 - d2 * m02;
        let x23 = d2 - d0 * m02;
        let x32 = d1 - d2 * m12;
        let x33 = d2 - d1 * m12;
        let den = x11 * x23 * x32 + x12 * x21 * x33;
        if (!(abs(den) > 0.0)) {
          break;
        }
        let detJ = 0.5 / den;
        d0 += (-x23 * x32 * r1 - x12 * x33 * r2 + x12 * x23 * r3) * detJ;
        d1 += (-x21 * x33 * r1 + x11 * x33 * r2 - x11 * x23 * r3) * detJ;
        d2 += (x21 * x32 * r1 - x11 * x32 * r2 - x12 * x21 * r3) * detJ;
      }
      var v1: array<f32, 3>;
      var v2: array<f32, 3>;
      var v3: array<f32, 3>;
      for (var k = 0; k < 3; k++) {
        v1[k] = d0 * x[k] - d1 * x[3 + k];
        v2[k] = d0 * x[k] - d2 * x[6 + k];
      }
      v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
      v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
      v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
      let o = 12 * n_sols;
      for (var r = 0; r < 3; r++) {
        for (var cI = 0; cI < 3; cI++) {
          (*P)[o + 3 * r + cI] = v1[r] * XX[cI] + v2[r] * XX[3 + cI] + v3[r] * XX[6 + cI];
        }
      }
      var ok = 1;
      for (var r = 0; r < 3; r++) {
        let tr = d0 * x[r] - ((*P)[o + 3 * r] * X[0] + (*P)[o + 3 * r + 1] * X[1] + (*P)[o + 3 * r + 2] * X[2]);
        (*P)[o + 9 + r] = tr;
        if (!(abs(tr) < JPO_BIG)) {
          ok = 0;
        }
      }
      if (ok != 0 && n_sols < JPO_MAX_P) {
        n_sols += 1;
      }
    }
    if (n_sols > 0 && G != 0) {
      break;
    }
    if (n_sols >= JPO_MAX_P) {
      break;
    }
  }
  return n_sols;
}

// ---------------------------------------------------------------------------------------------------
// Scores (division-free outlier test, warp-uniform start).

fn jpo_essential_poses_at(E: ptr<function, array<f32, 90>>, eo: i32, P: ptr<function, array<f32, 48>>) {
  let e0 = (*E)[eo]; let e1 = (*E)[eo + 1]; let e2 = (*E)[eo + 2];
  let e3 = (*E)[eo + 3]; let e4 = (*E)[eo + 4]; let e5 = (*E)[eo + 5];
  let e6 = (*E)[eo + 6]; let e7 = (*E)[eo + 7]; let e8 = (*E)[eo + 8];
  let c0 = vec3f(e0, e3, e6);
  let c1 = vec3f(e1, e4, e7);
  let c2 = vec3f(e2, e5, e8);
  let u12 = cross(c0, c1);
  let u13 = cross(c0, c2);
  let u23 = cross(c1, c2);
  let n12 = dot(u12, u12);
  let n13 = dot(u13, u13);
  let n23 = dot(u23, u23);
  var w1 = c0;
  var w2 = u12;
  if (n12 > n13) {
    if (n12 <= n23) {
      w1 = c1;
      w2 = u23;
    }
  } else {
    if (n13 > n23) {
      w1 = c0;
      w2 = u13;
    } else {
      w1 = c1;
      w2 = u23;
    }
  }
  w1 = w1 * inverseSqrt(dot(w1, w1));
  w2 = w2 * inverseSqrt(dot(w2, w2));
  let w0 = -cross(w2, w1);
  var v0 = vec3f(w1.x * e0 + w1.y * e3 + w1.z * e6,
                 w1.x * e1 + w1.y * e4 + w1.z * e7,
                 w1.x * e2 + w1.y * e5 + w1.z * e8);
  var v1 = -vec3f(w0.x * e0 + w0.y * e3 + w0.z * e6,
                  w0.x * e1 + w0.y * e4 + w0.z * e7,
                  w0.x * e2 + w0.y * e5 + w0.z * e8);
  v0 = v0 * inverseSqrt(dot(v0, v0));
  v1 = v1 - dot(v0, v1) * v0;
  v1 = v1 * inverseSqrt(dot(v1, v1));
  let v2 = cross(v0, v1);
  for (var k = 0; k < 2; k++) {
    let sg = select(-1.0, 1.0, k == 0);
    let r0 = sg * (w0.x * v0 + w1.x * v1) + w2.x * v2;
    let r1 = sg * (w0.y * v0 + w1.y * v1) + w2.y * v2;
    let r2 = sg * (w0.z * v0 + w1.z * v1) + w2.z * v2;
    for (var j = 0; j < 2; j++) {
      let o = 12 * (2 * k + j);
      (*P)[o + 0] = r0.x; (*P)[o + 1] = r0.y; (*P)[o + 2] = r0.z;
      (*P)[o + 3] = r1.x; (*P)[o + 4] = r1.y; (*P)[o + 5] = r1.z;
      (*P)[o + 6] = r2.x; (*P)[o + 7] = r2.y; (*P)[o + 8] = r2.z;
      let t = select(-w2, w2, j == 0);
      (*P)[o + 9] = t.x; (*P)[o + 10] = t.y; (*P)[o + 11] = t.z;
    }
  }
}

fn jpo_cheirality_at(P: ptr<function, array<f32, 48>>, po: i32, b10: f32, b11: f32, b12: f32, b20: f32, b21: f32,
                     b22: f32) -> i32 {
  let r0 = (*P)[po + 0] * b10 + (*P)[po + 1] * b11 + (*P)[po + 2] * b12;
  let r1 = (*P)[po + 3] * b10 + (*P)[po + 4] * b11 + (*P)[po + 5] * b12;
  let r2 = (*P)[po + 6] * b10 + (*P)[po + 7] * b11 + (*P)[po + 8] * b12;
  let a = -(r0 * b20 + r1 * b21 + r2 * b22);
  let bb1 = -(r0 * (*P)[po + 9] + r1 * (*P)[po + 10] + r2 * (*P)[po + 11]);
  let bb2 = b20 * (*P)[po + 9] + b21 * (*P)[po + 10] + b22 * (*P)[po + 11];
  let l1 = bb1 - a * bb2;
  let l2 = -a * bb1 + bb2;
  let md = 0.01 * (1.0 - a * a);
  return select(0, 1, l1 > md && l2 > md);
}

fn jpo_score_rel_at(P: ptr<function, array<f32, 48>>, po: i32, E: ptr<function, array<f32, 90>>, eo: i32,
                    off: u32, n: u32, inv_sq_thr: f32, bound: f32, start: u32, pre_k: u32, pre_min: u32) -> f32 {
  var score_sum = 0.0;
  var inl = 0u;
  let sq_thr = 1.0 / inv_sq_thr;
  let e0 = (*E)[eo + 0]; let e1 = (*E)[eo + 1]; let e2 = (*E)[eo + 2];
  let e3 = (*E)[eo + 3]; let e4 = (*E)[eo + 4]; let e5 = (*E)[eo + 5];
  let e6 = (*E)[eo + 6]; let e7 = (*E)[eo + 7]; let e8 = (*E)[eo + 8];
  for (var i = 0u; i < n; i++) {
    var pi = start + i;
    if (pi >= n) {
      pi -= n;
    }
    let o = off + JPO_REL_STRIDE * pi;
    let x1 = pts[o];
    let y1 = pts[o + 1u];
    let x2 = pts[o + 2u];
    let y2 = pts[o + 3u];
    let a0 = e0 * x1 + e1 * y1 + e2;
    let a1 = e3 * x1 + e4 * y1 + e5;
    let a2 = e6 * x1 + e7 * y1 + e8;
    let b0 = e0 * x2 + e3 * y2 + e6;
    let b1 = e1 * x2 + e4 * y2 + e7;
    let Cc = x2 * a0 + y2 * a1 + a2;
    let c2 = Cc * Cc;
    let den = (a0 * a0 + a1 * a1 + b0 * b0 + b1 * b1) * sq_thr;
    var add = 1.0;
    if (c2 < den) {
      let i1 = inverseSqrt(x1 * x1 + y1 * y1 + 1.0);
      let i2 = inverseSqrt(x2 * x2 + y2 * y2 + 1.0);
      if (jpo_cheirality_at(P, po, x1 * i1, y1 * i1, i1, x2 * i2, y2 * i2, i2) != 0) {
        add = c2 / den;
        inl += 1u;
      }
    }
    score_sum += add;
    if ((i & 15u) == 15u) {
      if (score_sum > bound) {
        break;
      }
      if (i + 1u == pre_k && inl < pre_min) {
        return JPO_BIG;
      }
    }
  }
  return score_sum;
}

fn jpo_score_abs_at(P: ptr<function, array<f32, 48>>, po: i32, off: u32, n: u32, inv_sq_thr: f32, bound: f32,
                    start: u32, pre_k: u32, pre_min: u32) -> f32 {
  var score_sum = 0.0;
  var inl = 0u;
  let sq_thr = 1.0 / inv_sq_thr;
  let r0 = (*P)[po + 0]; let r1 = (*P)[po + 1]; let r2 = (*P)[po + 2];
  let r3 = (*P)[po + 3]; let r4 = (*P)[po + 4]; let r5 = (*P)[po + 5];
  let r6 = (*P)[po + 6]; let r7 = (*P)[po + 7]; let r8 = (*P)[po + 8];
  let t0 = (*P)[po + 9]; let t1 = (*P)[po + 10]; let t2 = (*P)[po + 11];
  for (var i = 0u; i < n; i++) {
    var pi = start + i;
    if (pi >= n) {
      pi -= n;
    }
    let o = off + JPO_ABS_STRIDE * pi;
    let X = pts[o + 2u];
    let Y = pts[o + 3u];
    let Z = pts[o + 4u];
    let z0 = r0 * X + r1 * Y + r2 * Z + t0;
    let z1 = r3 * X + r4 * Y + r5 * Z + t1;
    let z2 = r6 * X + r7 * Y + r8 * Z + t2;
    var e2 = 1.0;
    if (z2 > 0.0) {
      let d0 = z0 - z2 * pts[o];
      let d1 = z1 - z2 * pts[o + 1u];
      let num = d0 * d0 + d1 * d1;
      let den = z2 * z2 * sq_thr;
      if (num < den) {
        e2 = num / den;
        inl += 1u;
      }
    }
    score_sum += e2;
    if ((i & 15u) == 15u) {
      if (score_sum > bound) {
        break;
      }
      if (i + 1u == pre_k && inl < pre_min) {
        return JPO_BIG;
      }
    }
  }
  return score_sum;
}

// ---------------------------------------------------------------------------------------------------
// Hypotheses.

fn jpo_rel_sample(off: u32, n: u32, seed: u32, problem: u32, iter: u32, b1: ptr<function, array<f32, 15>>,
                  b2: ptr<function, array<f32, 15>>) {
  var idx: array<u32, 5>;
  jpo_sample(jpo_sample_base(seed, problem, iter), n, 5, &idx);
  for (var k = 0; k < 5; k++) {
    let o = off + JPO_REL_STRIDE * idx[k];
    let x1 = pts[o];
    let y1 = pts[o + 1u];
    let x2 = pts[o + 2u];
    let y2 = pts[o + 3u];
    let i1 = inverseSqrt(x1 * x1 + y1 * y1 + 1.0);
    let i2 = inverseSqrt(x2 * x2 + y2 * y2 + 1.0);
    (*b1)[3 * k] = x1 * i1;
    (*b1)[3 * k + 1] = y1 * i1;
    (*b1)[3 * k + 2] = i1;
    (*b2)[3 * k] = x2 * i2;
    (*b2)[3 * k + 1] = y2 * i2;
    (*b2)[3 * k + 2] = i2;
  }
}

fn jpo_rel_hypothesis(off: u32, n: u32, seed: u32, problem: u32, iter: u32, inv_sq_thr: f32, bound: f32,
                      pre_k: u32, pre_min: u32, best_sol: ptr<function, i32>) -> f32 {
  let start = jpo_hash(jpo_sample_base(seed, problem, iter & ~31u) ^ 0x5bd1e995u) % n;
  var b1: array<f32, 15>;
  var b2: array<f32, 15>;
  var E: array<f32, 90>;
  jpo_rel_sample(off, n, seed, problem, iter, &b1, &b2);
  let ns = jpo_relpose_5pt(&b1, &b2, &E);
  var best = JPO_BIG;
  *best_sol = -1;
  for (var s = 0; s < ns; s++) {
    var P4: array<f32, 48>;
    jpo_essential_poses_at(&E, 9 * s, &P4);
    for (var k = 0; k < 2; k++) {
      let o = 24 * k;
      let r0 = P4[o + 0] * b1[0] + P4[o + 1] * b1[1] + P4[o + 2] * b1[2];
      let r1 = P4[o + 3] * b1[0] + P4[o + 4] * b1[1] + P4[o + 5] * b1[2];
      let r2 = P4[o + 6] * b1[0] + P4[o + 7] * b1[1] + P4[o + 8] * b1[2];
      let a = -(r0 * b2[0] + r1 * b2[1] + r2 * b2[2]);
      let bb1 = -(r0 * P4[o + 9] + r1 * P4[o + 10] + r2 * P4[o + 11]);
      let bb2 = b2[0] * P4[o + 9] + b2[1] * P4[o + 10] + b2[2] * P4[o + 11];
      let l1 = bb1 - a * bb2;
      let l2 = -a * bb1 + bb2;
      let md = 0.01 * (1.0 - a * a);
      var j = -1;
      if (l1 > md && l2 > md) {
        j = 0;
      } else if (-l1 > md && -l2 > md) {
        j = 1;
      }
      if (j < 0) {
        continue;
      }
      let po = o + 12 * j;
      var front = 1;
      for (var pt = 1; pt < 5; pt++) {
        if (jpo_cheirality_at(&P4, po, b1[3 * pt], b1[3 * pt + 1], b1[3 * pt + 2], b2[3 * pt], b2[3 * pt + 1],
                              b2[3 * pt + 2]) == 0) {
          front = 0;
          break;
        }
      }
      if (front == 0) {
        continue;
      }
      let bnd = select(bound, best, best < bound);
      let sc = jpo_score_rel_at(&P4, po, &E, 9 * s, off, n, inv_sq_thr, bnd, start, pre_k, pre_min);
      if (sc < best) {
        best = sc;
        *best_sol = 4 * s + 2 * k + j;
      }
    }
  }
  return best;
}

fn jpo_abs_sample(off: u32, n: u32, seed: u32, problem: u32, iter: u32, xs: ptr<function, array<f32, 9>>,
                  Xs: ptr<function, array<f32, 9>>) {
  var idx: array<u32, 5>;
  jpo_sample(jpo_sample_base(seed, problem, iter), n, 3, &idx);
  for (var k = 0; k < 3; k++) {
    let o = off + JPO_ABS_STRIDE * idx[k];
    let x = pts[o];
    let y = pts[o + 1u];
    let inv = inverseSqrt(x * x + y * y + 1.0);
    (*xs)[3 * k] = x * inv;
    (*xs)[3 * k + 1] = y * inv;
    (*xs)[3 * k + 2] = inv;
    (*Xs)[3 * k] = pts[o + 2u];
    (*Xs)[3 * k + 1] = pts[o + 3u];
    (*Xs)[3 * k + 2] = pts[o + 4u];
  }
}

fn jpo_abs_hypothesis(off: u32, n: u32, seed: u32, problem: u32, iter: u32, inv_sq_thr: f32, bound: f32,
                      pre_k: u32, pre_min: u32, best_sol: ptr<function, i32>) -> f32 {
  let start = jpo_hash(jpo_sample_base(seed, problem, iter & ~31u) ^ 0x5bd1e995u) % n;
  var xs: array<f32, 9>;
  var Xs: array<f32, 9>;
  var P: array<f32, 48>;
  jpo_abs_sample(off, n, seed, problem, iter, &xs, &Xs);
  let ns = jpo_p3p(&xs, &Xs, &P);
  var best = JPO_BIG;
  *best_sol = -1;
  for (var s = 0; s < ns; s++) {
    let bnd = select(bound, best, best < bound);
    let sc = jpo_score_abs_at(&P, 12 * s, off, n, inv_sq_thr, bnd, start, pre_k, pre_min);
    if (sc < best) {
      best = sc;
      *best_sol = s;
    }
  }
  return best;
}

// ---------------------------------------------------------------------------------------------------
// Entry points with fused workgroup min-reduction (workgroupBarrier stays in uniform control flow).

@compute @workgroup_size(64, 1, 1)
fn round_rel(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wg_id: vec3u,
             @builtin(local_invocation_index) lid: u32) {
  var s = -1;
  var sc = JPO_BIG;
  if (wg_id.y < prm.n_items) {
    let it = items[wg_id.y];
    if (gid.x < it.count) {
      sc = jpo_rel_hypothesis(it.first * JPO_REL_STRIDE - prm.pts_base, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                              it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s);
    }
  }
  wg_score[lid] = select(JPO_BIG, sc, s >= 0);
  wg_h[lid] = gid.x;
  wg_sol[lid] = s;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      let sb = wg_sol[lid + stride];
      if (sb >= 0) {
        let sa = wg_sol[lid];
        let sc_a = wg_score[lid];
        let sc_b = wg_score[lid + stride];
        let ha = wg_h[lid];
        let hb = wg_h[lid + stride];
        if (sa < 0 || sc_b < sc_a || (sc_b == sc_a && hb < ha)) {
          wg_score[lid] = sc_b;
          wg_h[lid] = hb;
          wg_sol[lid] = sb;
        }
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u && wg_id.y < prm.n_items) {
    let o = wg_id.y * prm.blocks_per_item + wg_id.x;
    blocks[o].score = wg_score[0];
    blocks[o].h = wg_h[0];
    blocks[o].sol = wg_sol[0];
    blocks[o].pad = 0u;
  }
}

@compute @workgroup_size(256, 1, 1)
fn round_abs(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wg_id: vec3u,
             @builtin(local_invocation_index) lid: u32) {
  var s = -1;
  var sc = JPO_BIG;
  if (wg_id.y < prm.n_items) {
    let it = items[wg_id.y];
    if (gid.x < it.count) {
      sc = jpo_abs_hypothesis(it.first * JPO_ABS_STRIDE - prm.pts_base, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                              it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s);
    }
  }
  wg_score[lid] = select(JPO_BIG, sc, s >= 0);
  wg_h[lid] = gid.x;
  wg_sol[lid] = s;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      let sb = wg_sol[lid + stride];
      if (sb >= 0) {
        let sa = wg_sol[lid];
        let sc_a = wg_score[lid];
        let sc_b = wg_score[lid + stride];
        let ha = wg_h[lid];
        let hb = wg_h[lid + stride];
        if (sa < 0 || sc_b < sc_a || (sc_b == sc_a && hb < ha)) {
          wg_score[lid] = sc_b;
          wg_h[lid] = hb;
          wg_sol[lid] = sb;
        }
      }
    }
    workgroupBarrier();
  }
  if (lid == 0u && wg_id.y < prm.n_items) {
    let o = wg_id.y * prm.blocks_per_item + wg_id.x;
    blocks[o].score = wg_score[0];
    blocks[o].h = wg_h[0];
    blocks[o].sol = wg_sol[0];
    blocks[o].pad = 0u;
  }
}
