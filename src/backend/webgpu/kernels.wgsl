// The kernels in WGSL: a port of src/kernels/kernels.inc (real = f32) with fused workgroup
// min-reduction entry points (round_rel @ 64 threads, round_abs @ 256 threads). The host reduces the
// few block winners per item; a winner's model comes from the invocation that found it.
//
// The solvers are ported from PoseLib (https://github.com/PoseLib/PoseLib), BSD-3-Clause:
//   Copyright (c) 2020, Viktor Larsson. All rights reserved.
//   relpose_5pt (Nister's five-point method), p3p (Ding et al., authors Yaqing Ding and Mark Shachkov),
//   the Sturm bracketing of misc/sturm.h and the cubic of misc/univariate.cc.
// See LICENSE.PoseLib for the full notice.
//
// Arrays declared in a loop and expected to start at zero say so (`= array<...>()`): the declaration alone
// should reset them on every pass, but on Vulkan (Dawn's SPIR-V) they keep the values of the last one.

const JPO_TOL: f32 = 1.0e-6;
const JPO_CELL_DEPTH: i32 = 16;

const JPO_MAX_P: i32 = 4;
const JPO_REL_STRIDE: u32 = 4u;
const JPO_ABS_STRIDE: u32 = 5u;
const JPO_BIG: f32 = 3.0e38;
const JPO_POLISH_STEPS: i32 = 1;

// tan(g pi / 16 - pi / 2), in the chart 1 / z beyond -1 and 1 (jpo_cell_end in kernels.inc).
const JPO_CELL_END = array<f32, 17>(0.0, -0.19891236737965801, -0.41421356237309505, -0.66817863791929892, -1.0,
                                    -0.66817863791929892, -0.41421356237309505, -0.19891236737965801, 0.0,
                                    0.19891236737965801, 0.41421356237309505, 0.66817863791929892, 1.0,
                                    0.66817863791929892, 0.41421356237309505, 0.19891236737965801, 0.0);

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
  model: array<f32, 12>,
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
// Real roots of a polynomial of degree 10: a Sturm sequence on 16 cells, then Halley's method.

fn jpo_signchanges(svec: ptr<function, array<f32, 30>>, x: f32) -> i32 {
  var f2 = (*svec)[29];
  var f1 = (*svec)[27] + x * (*svec)[28];
  var neg_prev = f1 < 0.0;
  var count = select(0, 1, (f2 < 0.0) != neg_prev);
  for (var i = 8; i >= 0; i--) {
    let f0 = ((*svec)[3 * i] + x * (*svec)[3 * i + 1]) * f1 + (*svec)[3 * i + 2] * f2;
    let neg = f0 < 0.0;
    count += select(0, 1, neg != neg_prev);
    neg_prev = neg;
    f2 = f1;
    f1 = f0;
  }
  return count;
}

// The same at -infinity (left) or infinity, from the leading coefficients.
fn jpo_signchanges_end(svec: ptr<function, array<f32, 30>>, left: bool) -> i32 {
  let neg1 = ((*svec)[28] < 0.0) != left;
  var count = select(0, 1, neg1 != ((*svec)[29] < 0.0));
  for (var i = 8; i >= 0; i--) {
    count += select(0, 1, ((*svec)[3 * i + 1] < 0.0) != left);
  }
  return count;
}

fn jpo_sturm_sequence(c: ptr<function, array<f32, 11>>, fz: ptr<function, array<f32, 11>>,
                      svec: ptr<function, array<f32, 30>>) -> bool {
  if (!(abs((*c)[10]) > 0.0)) {
    return false;
  }
  let c_inv = 1.0 / (*c)[10];
  var size = 0.0;
  for (var i = 0; i < 10; i++) {
    let v = (*c)[i] * c_inv;
    (*fz)[i] = v;
    size += abs(v);
  }
  (*fz)[10] = 1.0;
  if (!(size < JPO_BIG)) {
    return false;
  }
  var f: array<f32, 33>;
  for (var i = 0; i < 11; i++) {
    f[i] = (*fz)[i];
  }
  for (var i = 0; i < 10; i++) {
    f[11 + i] = (*fz)[i + 1] * (f32(i + 1) / 10.0);
  }
  var o1 = 0;
  var o2 = 11;
  var o3 = 22;
  for (var i = 0; i < 9; i++) {
    let q1 = f[o1 + 10 - i] * f[o2 + 9 - i];
    let q0 = f[o1 + 9 - i] * f[o2 + 9 - i] - f[o1 + 10 - i] * f[o2 + 8 - i];
    f[o3] = f[o1] - q0 * f[o2];
    for (var j = 1; j < 9 - i; j++) {
      f[o3 + j] = f[o1 + j] - q1 * f[o2 + j - 1] - q0 * f[o2 + j];
    }
    let lead = -abs(f[o3 + 8 - i]);
    let li = 1.0 / lead;
    for (var j = 0; j < 9 - i; j++) {
      f[o3 + j] = f[o3 + j] * li;
    }
    let tmp = o1;
    o1 = o2;
    o2 = o3;
    o3 = tmp;
    (*svec)[3 * i] = q0;
    (*svec)[3 * i + 1] = q1;
    (*svec)[3 * i + 2] = lead;
  }
  (*svec)[27] = f[o1];
  (*svec)[28] = f[o1 + 1];
  (*svec)[29] = f[o2];
  return true;
}

// The cell of every real root, from the left: cell[k] for the k-th root, and passed[g] roots left of end g.
fn jpo_root_cells(svec: ptr<function, array<f32, 30>>, cell: ptr<function, array<i32, 10>>,
                  passed: ptr<function, array<i32, 17>>) -> i32 {
  let first = jpo_signchanges_end(svec, true);
  var n = 0;
  (*passed)[0] = 0;
  for (var g = 1; g <= 16; g++) {
    var count: i32;
    if (g == 16) {
      count = jpo_signchanges_end(svec, false);
    } else {
      var x = JPO_CELL_END[g];
      if (g < 4 || g > 12) {
        x = 1.0 / x;
      }
      count = jpo_signchanges(svec, x);
    }
    let here = first - count;
    (*passed)[g] = here;
    for (var t = 0; t < 10; t++) {
      if (n >= here || n >= 10) {
        break;
      }
      (*cell)[n] = g - 1;
      n += 1;
    }
  }
  return n;
}

// Root number k of the cell. Returns false if there is none.
fn jpo_root(fz: ptr<function, array<f32, 11>>, svec: ptr<function, array<f32, 30>>, k: i32, cell: i32, na_in: i32,
            nb_in: i32, root: ptr<function, f32>) -> bool {
  let outer = cell < 4 || cell >= 12;
  var na = na_in;
  var nb = nb_in;
  var a = JPO_CELL_END[cell];
  var b = JPO_CELL_END[cell + 1];
  if (nb - na > 1) {
    let first = jpo_signchanges_end(svec, true);
    for (var depth = 0; depth < JPO_CELL_DEPTH; depth++) {
      if (nb - na <= 1) {
        break;
      }
      let m = (a + b) * 0.5;
      var x = m;
      if (outer) {
        x = 1.0 / m;
      }
      let nm = first - jpo_signchanges(svec, x);
      if (k < nm) {
        b = m;
        nb = nm;
      } else {
        a = m;
        na = nm;
      }
    }
    if (nb - na > 1 && k != na) {
      return false;
    }
  }
  var p: array<f32, 11>;
  for (var i = 0; i < 11; i++) {
    p[i] = select((*fz)[i], (*fz)[10 - i], outer);
  }
  var fa = p[10];
  var fb = p[10];
  for (var i = 9; i >= 0; i--) {
    fa = fa * a + p[i];
    fb = fb * b + p[i];
  }
  if ((fa < 0.0) == (fb < 0.0)) {
    return false;
  }
  var dx = abs(b - a);
  let tol = 5.0e-4 * dx;
  var x = a + (b - a) * (fa / (fa - fb));
  if (!((x - a) * (x - b) < 0.0)) {
    x = (a + b) * 0.5;
  }
  for (var it = 0; it < 48; it++) {
    var f = p[10] * x + p[9];
    var g = p[10];
    var h = 0.0;
    for (var i = 8; i >= 0; i--) {
      h = h * x + g;
      g = g * x + f;
      f = f * x + p[i];
    }
    if ((f < 0.0) == (fa < 0.0)) {
      a = x;
    } else {
      b = x;
    }
    let gg = g * g;
    let fh = f * h;
    let step = f * g / (gg - fh);
    let nx = x - step;
    if ((nx - a) * (nx - b) <= 0.0 && abs(step) <= 0.5 * dx && gg > abs(fh)) {
      x = nx;
      dx = abs(step);
    } else {
      dx = abs(b - a) * 0.5;
      x = (a + b) * 0.5;
    }
    if (!(dx > tol)) {
      break;
    }
  }
  if (outer) {
    x = 1.0 / x;
  }
  *root = x;
  return true;
}

// ---------------------------------------------------------------------------------------------------
// Five-point relative pose (Nister).

// Adds the product of the quadric q[o ..] and entry e of E(x, y, z) to the cubic c.
fn jpo_add_cubic(q: ptr<function, array<f32, 60>>, o: i32, N: ptr<function, array<f32, 36>>, e: i32,
                 c: ptr<function, array<f32, 20>>) {
  let x = (*N)[e];
  let y = (*N)[9 + e];
  let z = (*N)[18 + e];
  let w = (*N)[27 + e];
  let q0 = (*q)[o]; let q1 = (*q)[o + 1]; let q2 = (*q)[o + 2]; let q3 = (*q)[o + 3]; let q4 = (*q)[o + 4];
  let q5 = (*q)[o + 5]; let q6 = (*q)[o + 6]; let q7 = (*q)[o + 7]; let q8 = (*q)[o + 8]; let q9 = (*q)[o + 9];
  (*c)[0] += q0 * x;
  (*c)[1] += q4 * y;
  (*c)[2] += q0 * y + q1 * x;
  (*c)[3] += q1 * y + q4 * x;
  (*c)[4] += q0 * z + q2 * x;
  (*c)[5] += q0 * w + q3 * x;
  (*c)[6] += q4 * z + q5 * y;
  (*c)[7] += q4 * w + q6 * y;
  (*c)[8] += q1 * z + q2 * y + q5 * x;
  (*c)[9] += q1 * w + q3 * y + q6 * x;
  (*c)[10] += q2 * z + q7 * x;
  (*c)[11] += q2 * w + q3 * z + q8 * x;
  (*c)[12] += q3 * w + q9 * x;
  (*c)[13] += q5 * z + q7 * y;
  (*c)[14] += q5 * w + q6 * z + q8 * y;
  (*c)[15] += q6 * w + q9 * y;
  (*c)[16] += q7 * z;
  (*c)[17] += q7 * w + q8 * z;
  (*c)[18] += q8 * w + q9 * z;
  (*c)[19] += q9 * w;
}

// Adds s times the product of entries e and f of E(x, y, z) to the quadric q[o ..].
fn jpo_add_quadric(N: ptr<function, array<f32, 36>>, e: i32, f: i32, s: f32, q: ptr<function, array<f32, 60>>, o: i32) {
  let a0 = s * (*N)[e];
  let a1 = s * (*N)[9 + e];
  let a2 = s * (*N)[18 + e];
  let a3 = s * (*N)[27 + e];
  let b0 = (*N)[f];
  let b1 = (*N)[9 + f];
  let b2 = (*N)[18 + f];
  let b3 = (*N)[27 + f];
  (*q)[o] += a0 * b0;
  (*q)[o + 1] += a0 * b1 + a1 * b0;
  (*q)[o + 2] += a0 * b2 + a2 * b0;
  (*q)[o + 3] += a0 * b3 + a3 * b0;
  (*q)[o + 4] += a1 * b1;
  (*q)[o + 5] += a1 * b2 + a2 * b1;
  (*q)[o + 6] += a1 * b3 + a3 * b1;
  (*q)[o + 7] += a2 * b2;
  (*q)[o + 8] += a2 * b3 + a3 * b2;
  (*q)[o + 9] += a3 * b3;
}

fn jpo_5pt_setup(b1: ptr<function, array<f32, 15>>, b2: ptr<function, array<f32, 15>>, N: ptr<function, array<f32, 36>>,
                 A: ptr<function, array<f32, 60>>, c: ptr<function, array<f32, 11>>) -> bool {
  var V: array<f32, 45>;
  for (var k = 0; k < 5; k++) {
    var col: array<f32, 9>;
    for (var r = 0; r < 3; r++) {
      for (var i = 0; i < 3; i++) {
        col[3 * r + i] = (*b2)[3 * k + r] * (*b1)[3 * k + i];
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
    var tail = 0.0;
    for (var i = k + 1; i < 9; i++) {
      tail += col[i] * col[i];
    }
    let nrm = sqrt(tail + col[k] * col[k]);
    if (!(nrm > 0.0)) {
      return false;
    }
    let head = col[k] + select(nrm, -nrm, col[k] < 0.0);
    let vn = inverseSqrt(tail + head * head);
    V[9 * k + k] = head * vn;
    for (var i = k + 1; i < 9; i++) {
      V[9 * k + i] = col[i] * vn;
    }
  }
  for (var v = 0; v < 4; v++) {
    var q = array<f32, 9>();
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
      (*N)[9 * v + i] = q[i];
    }
  }

  var C: array<f32, 200>;
  {
    // L = E E' - 0.5 trace(E E') I, symmetric: 00 01 02 11 12 22.
    var L: array<f32, 60>;
    var at = 0;
    for (var i = 0; i < 3; i++) {
      for (var j = i; j < 3; j++) {
        for (var k = 0; k < 3; k++) {
          jpo_add_quadric(N, 3 * i + k, 3 * j + k, 1.0, &L, at);
        }
        at += 10;
      }
    }
    for (var m = 0; m < 10; m++) {
      let tr = 0.5 * (L[m] + L[30 + m] + L[50 + m]);
      L[m] -= tr;
      L[30 + m] -= tr;
      L[50 + m] -= tr;
    }
    for (var i = 0; i < 3; i++) {
      let l0 = 10 * i;
      let l1 = select(20 + 10 * i, 10, i == 0);
      let l2 = select(30 + 10 * i, 20, i == 0);
      for (var j = 0; j < 3; j++) {
        var t = array<f32, 20>();
        jpo_add_cubic(&L, l0, N, j, &t);
        jpo_add_cubic(&L, l1, N, 3 + j, &t);
        jpo_add_cubic(&L, l2, N, 6 + j, &t);
        for (var m = 0; m < 20; m++) {
          C[20 * (3 * i + j) + m] = t[m];
        }
      }
    }
    // det(E), expanded along the first row; the three minors take the place of L.
    var t: array<f32, 20>;
    L = array<f32, 60>();
    for (var i = 0; i < 3; i++) {
      let c1 = select(i + 1, 0, i == 2);
      let c2 = select(i - 1, 2, i == 0);
      jpo_add_quadric(N, 3 + c1, 6 + c2, 1.0, &L, 10 * i);
      jpo_add_quadric(N, 3 + c2, 6 + c1, -1.0, &L, 10 * i);
      jpo_add_cubic(&L, 10 * i, N, i, &t);
    }
    for (var m = 0; m < 20; m++) {
      C[180 + m] = t[m];
    }
  }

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
      return false;
    }
    var row: array<f32, 20>;
    let inv = 1.0 / C[20 * piv + col];
    for (var j = col + 1; j < 20; j++) {
      let v = C[20 * piv + j] * inv;
      row[j] = v;
      C[20 * piv + j] = C[20 * col + j];
      C[20 * col + j] = v;
    }
    C[20 * piv + col] = C[20 * col + col];
    for (var r = col + 1; r < 10; r++) {
      let f = C[20 * r + col];
      for (var j = col + 1; j < 20; j++) {
        C[20 * r + j] -= f * row[j];
      }
    }
  }
  for (var r = 9; r >= 4; r--) {
    var row: array<f32, 10>;
    for (var j = 0; j < 10; j++) {
      row[j] = C[20 * r + 10 + j];
    }
    for (var k = r + 1; k < 10; k++) {
      let f = C[20 * r + k];
      for (var j = 0; j < 10; j++) {
        row[j] -= f * (*A)[10 * (k - 4) + j];
      }
    }
    for (var j = 0; j < 10; j++) {
      (*A)[10 * (r - 4) + j] = row[j];
    }
  }

  var P: array<f32, 12>;
  var Q: array<f32, 12>;
  var R: array<f32, 15>;
  for (var i = 0; i < 3; i++) {
    let ra = 20 * i;
    let rb = ra + 10;
    P[4 * i + 0] = (*A)[ra + 2];
    P[4 * i + 1] = (*A)[ra + 1] - (*A)[rb + 2];
    P[4 * i + 2] = (*A)[ra + 0] - (*A)[rb + 1];
    P[4 * i + 3] = -(*A)[rb + 0];
    Q[4 * i + 0] = (*A)[ra + 5];
    Q[4 * i + 1] = (*A)[ra + 4] - (*A)[rb + 5];
    Q[4 * i + 2] = (*A)[ra + 3] - (*A)[rb + 4];
    Q[4 * i + 3] = -(*A)[rb + 3];
    R[5 * i + 0] = (*A)[ra + 9];
    R[5 * i + 1] = (*A)[ra + 8] - (*A)[rb + 9];
    R[5 * i + 2] = (*A)[ra + 7] - (*A)[rb + 8];
    R[5 * i + 3] = (*A)[ra + 6] - (*A)[rb + 7];
    R[5 * i + 4] = -(*A)[rb + 6];
  }
  *c = array<f32, 11>();
  for (var t = 0; t < 3; t++) {
    let j = select(t + 1, 0, t == 2);
    let k = select(t - 1, 2, t == 0);
    var mnr = array<f32, 8>();
    for (var a = 0; a < 4; a++) {
      for (var b = 0; b < 5; b++) {
        mnr[a + b] += Q[4 * j + a] * R[5 * k + b] - Q[4 * k + a] * R[5 * j + b];
      }
    }
    for (var a = 0; a < 4; a++) {
      for (var d = 0; d < 8; d++) {
        (*c)[a + d] += P[4 * t + a] * mnr[d];
      }
    }
  }
  return true;
}

// x and y of a root z, from the two of the three equations with the largest determinant.
fn jpo_5pt_xy(A: ptr<function, array<f32, 60>>, z: f32, xyz: ptr<function, vec3f>) -> bool {
  var bx: array<f32, 3>;
  var by: array<f32, 3>;
  var bb: array<f32, 3>;
  for (var i = 0; i < 3; i++) {
    let ra = 20 * i;
    let rb = ra + 10;
    bx[i] = (((*A)[ra] - (*A)[rb + 1] - (*A)[rb] * z) * z + ((*A)[ra + 1] - (*A)[rb + 2])) * z + (*A)[ra + 2];
    by[i] = (((*A)[ra + 3] - (*A)[rb + 4] - (*A)[rb + 3] * z) * z + ((*A)[ra + 4] - (*A)[rb + 5])) * z + (*A)[ra + 5];
    bb[i] = ((((*A)[ra + 6] - (*A)[rb + 7] - (*A)[rb + 6] * z) * z + ((*A)[ra + 7] - (*A)[rb + 8])) * z +
             ((*A)[ra + 8] - (*A)[rb + 9])) * z + (*A)[ra + 9];
  }
  var det = bx[0] * by[1] - bx[1] * by[0];
  var nx = bb[1] * by[0] - bb[0] * by[1];
  var ny = bx[1] * bb[0] - bx[0] * bb[1];
  for (var i = 0; i < 2; i++) {
    let d = bx[i] * by[2] - bx[2] * by[i];
    if (abs(d) > abs(det)) {
      det = d;
      nx = bb[2] * by[i] - bb[i] * by[2];
      ny = bx[2] * bb[i] - bx[i] * bb[2];
    }
  }
  if (!(abs(det) > 0.0)) {
    return false;
  }
  let di = 1.0 / det;
  *xyz = vec3f(nx * di, ny * di, z);
  return true;
}

// Gauss-Newton steps on the six eliminated constraints.
fn jpo_5pt_polish(A: ptr<function, array<f32, 60>>, xyz: ptr<function, vec3f>) {
  var x = (*xyz).x;
  var y = (*xyz).y;
  var z = (*xyz).z;
  for (var it = 0; it < JPO_POLISH_STEPS; it++) {
    let xx = x * x;
    let yy = y * y;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    var lead = array<f32, 6>(xx * z, xx, yy * z, yy, xy * z, xy);
    var lead_x = array<f32, 6>(2.0 * xz, 2.0 * x, 0.0, 0.0, yz, y);
    var lead_y = array<f32, 6>(0.0, 0.0, 2.0 * yz, 2.0 * y, xz, x);
    var lead_z = array<f32, 6>(xx, 0.0, yy, 0.0, xy, 0.0);
    var a00 = 0.0;
    var a01 = 0.0;
    var a02 = 0.0;
    var a11 = 0.0;
    var a12 = 0.0;
    var a22 = 0.0;
    var g0 = 0.0;
    var g1 = 0.0;
    var g2 = 0.0;
    for (var r = 0; r < 6; r++) {
      let o = 10 * r;
      let c0 = (*A)[o]; let c1 = (*A)[o + 1]; let c2 = (*A)[o + 2]; let c3 = (*A)[o + 3]; let c4 = (*A)[o + 4];
      let c5 = (*A)[o + 5]; let c6 = (*A)[o + 6]; let c7 = (*A)[o + 7]; let c8 = (*A)[o + 8]; let c9 = (*A)[o + 9];
      let px = (c0 * z + c1) * z + c2;
      let py = (c3 * z + c4) * z + c5;
      let f = lead[r] + x * px + y * py + ((c6 * z + c7) * z + c8) * z + c9;
      let fx = lead_x[r] + px;
      let fy = lead_y[r] + py;
      let fz = lead_z[r] + x * (2.0 * c0 * z + c1) + y * (2.0 * c3 * z + c4) + (3.0 * c6 * z + 2.0 * c7) * z + c8;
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
  *xyz = vec3f(x, y, z);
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

// A pose: R by rows, then t.
struct JpoPose {
  r0: vec3f,
  r1: vec3f,
  r2: vec3f,
  t: vec3f,
}

// The frames of an essential matrix (kernels.inc): R = sg (w0 v0' + w1 v1') + w2 v2', t = +-w2.
struct JpoFrames {
  w0: vec3f,
  w1: vec3f,
  w2: vec3f,
  v0: vec3f,
  v1: vec3f,
  v2: vec3f,
}

// An essential matrix by rows; ok is false where x, y, z have none.
struct JpoEssential {
  e0: vec3f,
  e1: vec3f,
  e2: vec3f,
  ok: bool,
}

fn jpo_5pt_essential(N: ptr<function, array<f32, 36>>, xyz: vec3f) -> JpoEssential {
  var E: JpoEssential;
  let nrm2 = dot(xyz, xyz) + 1.0;
  E.ok = nrm2 < JPO_BIG;
  let s = vec4f(xyz, 1.0) * inverseSqrt(nrm2);
  let n0 = mat3x3f((*N)[0], (*N)[1], (*N)[2], (*N)[3], (*N)[4], (*N)[5], (*N)[6], (*N)[7], (*N)[8]);
  let n1 = mat3x3f((*N)[9], (*N)[10], (*N)[11], (*N)[12], (*N)[13], (*N)[14], (*N)[15], (*N)[16], (*N)[17]);
  let n2 = mat3x3f((*N)[18], (*N)[19], (*N)[20], (*N)[21], (*N)[22], (*N)[23], (*N)[24], (*N)[25], (*N)[26]);
  let n3 = mat3x3f((*N)[27], (*N)[28], (*N)[29], (*N)[30], (*N)[31], (*N)[32], (*N)[33], (*N)[34], (*N)[35]);
  E.e0 = s.x * n0[0] + s.y * n1[0] + s.z * n2[0] + s.w * n3[0];
  E.e1 = s.x * n0[1] + s.y * n1[1] + s.z * n2[1] + s.w * n3[1];
  E.e2 = s.x * n0[2] + s.y * n1[2] + s.z * n2[2] + s.w * n3[2];
  return E;
}

fn jpo_essential_frames(E: JpoEssential) -> JpoFrames {
  let c0 = vec3f(E.e0.x, E.e1.x, E.e2.x);
  let c1 = vec3f(E.e0.y, E.e1.y, E.e2.y);
  let c2 = vec3f(E.e0.z, E.e1.z, E.e2.z);
  let u12 = cross(c0, c1);
  let u13 = cross(c0, c2);
  let u23 = cross(c1, c2);
  let n12 = dot(u12, u12);
  let n13 = dot(u13, u13);
  let n23 = dot(u23, u23);
  let use13 = n13 >= n12;
  let use23 = n23 >= select(n12, n13, use13);
  var F: JpoFrames;
  F.w1 = normalize(select(c0, c1, use23));
  F.w2 = normalize(select(select(u12, u13, use13), u23, use23));
  F.w0 = cross(F.w1, F.w2);
  F.v0 = normalize(F.w1.x * E.e0 + F.w1.y * E.e1 + F.w1.z * E.e2);
  let v = -(F.w0.x * E.e0 + F.w0.y * E.e1 + F.w0.z * E.e2);
  F.v1 = normalize(v - dot(F.v0, v) * F.v0);
  F.v2 = cross(F.v0, F.v1);
  return F;
}

fn jpo_motion(F: JpoFrames, m: i32) -> JpoPose {
  let sg = select(-1.0, 1.0, m < 2);
  var P: JpoPose;
  P.r0 = sg * (F.w0.x * F.v0 + F.w1.x * F.v1) + F.w2.x * F.v2;
  P.r1 = sg * (F.w0.y * F.v0 + F.w1.y * F.v1) + F.w2.y * F.v2;
  P.r2 = sg * (F.w0.z * F.v0 + F.w1.z * F.v1) + F.w2.z * F.v2;
  P.t = select(-F.w2, F.w2, (m & 1) == 0);
  return P;
}

// The motion that has the five sample points in front of both cameras, or -1.
fn jpo_front_motion(F: JpoFrames, b1: ptr<function, array<f32, 15>>, b2: ptr<function, array<f32, 15>>) -> i32 {
  var m = -1;
  var sg = 1.0;
  var st = 1.0;
  for (var k = 0; k < 5; k++) {
    let p3 = vec3f((*b1)[3 * k], (*b1)[3 * k + 1], (*b1)[3 * k + 2]);
    let q3 = vec3f((*b2)[3 * k], (*b2)[3 * k + 1], (*b2)[3 * k + 2]);
    let p = dot(F.v2, p3);
    let q = dot(F.w2, q3);
    let flat_part = dot(F.v0, p3) * dot(F.w0, q3) + dot(F.v1, p3) * dot(F.w1, q3);
    if (k == 0) {
      for (var r = 0; r < 2; r++) {
        let a = p * q + select(-flat_part, flat_part, r == 0);
        let l1 = a * q - p;
        let l2 = q - a * p;
        let md = 0.01 - 0.01 * a * a;
        if (l1 > md && l2 > md) {
          m = 2 * r;
        }
        if (-l1 > md && -l2 > md) {
          m = 2 * r + 1;
        }
      }
      if (m < 0) {
        return -1;
      }
      sg = select(-1.0, 1.0, m < 2);
      st = select(-1.0, 1.0, (m & 1) == 0);
    } else {
      let a = p * q + sg * flat_part;
      let md = 0.01 - 0.01 * a * a;
      if (!(st * (a * q - p) > md && st * (q - a * p) > md)) {
        return -1;
      }
    }
  }
  return m;
}

fn jpo_cheirality(P: JpoPose, b1: vec3f, b2: vec3f) -> bool {
  let r = vec3f(dot(P.r0, b1), dot(P.r1, b1), dot(P.r2, b1));
  let a = -dot(r, b2);
  let bb1 = -dot(r, P.t);
  let bb2 = dot(b2, P.t);
  let md = 0.01 * (1.0 - a * a);
  return bb1 - a * bb2 > md && -a * bb1 + bb2 > md;
}

fn jpo_score_rel(P: JpoPose, E: JpoEssential, off: u32, n: u32, inv_sq_thr: f32, bound: f32, start: u32, pre_k: u32,
                 pre_min: u32) -> f32 {
  var score_sum = 0.0;
  var inl = 0u;
  let sq_thr = 1.0 / inv_sq_thr;
  let e0 = E.e0.x; let e1 = E.e0.y; let e2 = E.e0.z;
  let e3 = E.e1.x; let e4 = E.e1.y; let e5 = E.e1.z;
  let e6 = E.e2.x; let e7 = E.e2.y; let e8 = E.e2.z;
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
      if (jpo_cheirality(P, vec3f(x1, y1, 1.0) * i1, vec3f(x2, y2, 1.0) * i2)) {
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
                      pre_k: u32, pre_min: u32, best_sol: ptr<function, i32>,
                      model: ptr<function, array<f32, 12>>) -> f32 {
  let start = jpo_hash(jpo_sample_base(seed, problem, iter & ~31u) ^ 0x5bd1e995u) % n;
  *best_sol = -1;
  var b1: array<f32, 15>;
  var b2: array<f32, 15>;
  var N: array<f32, 36>;
  var A: array<f32, 60>;
  // The solutions with the five points in front of the cameras, gathered before any is scored: the
  // invocations of a subgroup keep different ones.
  var kept: array<vec3f, 10>;
  var kept_root: array<i32, 10>;
  var n_kept = 0;
  jpo_rel_sample(off, n, seed, problem, iter, &b1, &b2);
  {
    var c: array<f32, 11>;
    var fz: array<f32, 11>;
    var svec: array<f32, 30>;
    var cell: array<i32, 10>;
    var passed: array<i32, 17>;
    if (!jpo_5pt_setup(&b1, &b2, &N, &A, &c)) {
      return JPO_BIG;
    }
    if (!jpo_sturm_sequence(&c, &fz, &svec)) {
      return JPO_BIG;
    }
    let n_roots = jpo_root_cells(&svec, &cell, &passed);
    for (var k = 0; k < n_roots; k++) {
      var z: f32;
      var xyz: vec3f;
      let g = cell[k];
      if (!jpo_root(&fz, &svec, k, g, passed[g], passed[g + 1], &z)) {
        continue;
      }
      if (!jpo_5pt_xy(&A, z, &xyz)) {
        continue;
      }
      let E = jpo_5pt_essential(&N, xyz);
      if (!E.ok) {
        continue;
      }
      if (jpo_front_motion(jpo_essential_frames(E), &b1, &b2) < 0) {
        continue;
      }
      kept[n_kept] = xyz;
      kept_root[n_kept] = k;
      n_kept += 1;
    }
  }
  var best = JPO_BIG;
  for (var s = 0; s < n_kept; s++) {
    var xyz = kept[s];
    jpo_5pt_polish(&A, &xyz);
    let E = jpo_5pt_essential(&N, xyz);
    if (!E.ok) {
      continue;
    }
    let F = jpo_essential_frames(E);
    let m = jpo_front_motion(F, &b1, &b2);
    if (m < 0) {
      continue;
    }
    let P = jpo_motion(F, m);
    let sc = jpo_score_rel(P, E, off, n, inv_sq_thr, min(best, bound), start, pre_k, pre_min);
    if (sc < best) {
      best = sc;
      *best_sol = 4 * kept_root[s] + m;
      *model = array<f32, 12>(P.r0.x, P.r0.y, P.r0.z, P.r1.x, P.r1.y, P.r1.z, P.r2.x, P.r2.y, P.r2.z, P.t.x, P.t.y,
                              P.t.z);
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
                      pre_k: u32, pre_min: u32, best_sol: ptr<function, i32>,
                      model: ptr<function, array<f32, 12>>) -> f32 {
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
      for (var i = 0; i < 12; i++) {
        (*model)[i] = P[12 * s + i];
      }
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
  var model: array<f32, 12>;
  if (wg_id.y < prm.n_items) {
    let it = items[wg_id.y];
    if (gid.x < it.count) {
      sc = jpo_rel_hypothesis(it.first * JPO_REL_STRIDE - prm.pts_base, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                              it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s, &model);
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
  if (s >= 0 && gid.x == wg_h[0]) {
    blocks[wg_id.y * prm.blocks_per_item + wg_id.x].model = model;
  }
}

@compute @workgroup_size(256, 1, 1)
fn round_abs(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wg_id: vec3u,
             @builtin(local_invocation_index) lid: u32) {
  var s = -1;
  var sc = JPO_BIG;
  var model: array<f32, 12>;
  if (wg_id.y < prm.n_items) {
    let it = items[wg_id.y];
    if (gid.x < it.count) {
      sc = jpo_abs_hypothesis(it.first * JPO_ABS_STRIDE - prm.pts_base, it.n, prm.seed, it.problem, it.iter0 + gid.x,
                              it.inv_sq_thr, it.bound, it.pre_k, it.pre_min, &s, &model);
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
  if (s >= 0 && gid.x == wg_h[0]) {
    blocks[wg_id.y * prm.blocks_per_item + wg_id.x].model = model;
  }
}
