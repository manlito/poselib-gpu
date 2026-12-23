// The loops of point_loops.h, for one instruction set. The including file defines JPO_POINT_LOOPS, the
// name of the table.
#include "backend/cpu/point_loops.h"

#include "backend/cpu/lanes.h"

namespace jpo {
namespace {

// The points i..i+3 of a row-major array and which of them exist; the missing ones are zeros.
template <int Stride>
struct Rows {
  const double* p;
  double rest[4 * Stride];

  JPO_INLINE_MEMBER M64 at(const double* pts, size_t n, size_t i) {
    static const int64_t on[8] = {-1, -1, -1, -1, 0, 0, 0, 0};
    M64 m;
    if (n - i >= 4) {
      p = pts + Stride * i;
      std::memcpy(&m, on, sizeof(m));
      return m;
    }
    const size_t left = n - i;
    for (int k = 0; k < 4 * Stride; ++k) rest[k] = 0.0;
    std::memcpy(rest, pts + Stride * i, left * Stride * sizeof(double));
    p = rest;
    std::memcpy(&m, on + 4 - left, sizeof(m));
    return m;
  }
};

JPO_INLINE void write_mask(uint8_t* inliers, size_t i, size_t n, int m) {
  const int c = n - i < 4 ? static_cast<int>(n - i) : 4;
  for (int l = 0; l < c; ++l) inliers[i + l] = static_cast<uint8_t>((m >> l) & 1);
}

JPO_INLINE int bit_count(int m) {
  static const unsigned char pop4[16] = {0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4};
  return pop4[m];
}

// Appends the marked rows. Every row is written and the count moves on for the marked ones only, so the
// output never passes row i of an array of n.
template <int Stride>
JPO_INLINE void append(double* out, size_t count, const double* rows, int m, int lanes) {
  for (int l = 0; l < lanes; ++l) {
    std::memcpy(out + Stride * count, rows + Stride * l, Stride * sizeof(double));
    count += (m >> l) & 1;
  }
}

struct Sampson {
  F64 a0, a1, b0, b1, C, D;
};
JPO_INLINE Sampson sampson(const F64 E[9], const F64 p[4]) {
  Sampson s;
  s.a0 = E[0] * p[0] + E[1] * p[1] + E[2];
  s.a1 = E[3] * p[0] + E[4] * p[1] + E[5];
  const F64 a2 = E[6] * p[0] + E[7] * p[1] + E[8];
  s.b0 = E[0] * p[2] + E[3] * p[3] + E[6];
  s.b1 = E[1] * p[2] + E[4] * p[3] + E[7];
  s.C = p[2] * s.a0 + p[3] * s.a1 + a2;
  s.D = s.a0 * s.a0 + s.a1 * s.a1 + s.b0 * s.b0 + s.b1 * s.b1;
  return s;
}

template <int N>
JPO_INLINE void splat_all(const double* a, F64* out) {
  JPO_EACH(i, 0, N) out[i] = f64(a[i]); JPO_END;
}

double score_relpose_lanes(const double* essential, const double* Rm, const double* tv, const double* pts, size_t n,
                           double sq_thr, ScoreOutput* out) {
  const F64 zero = f64(0.0), one = f64(1.0), thr = f64(sq_thr), inv = f64(1.0 / sq_thr);
  const F64 near_thr = f64(out->near ? out->near_sq_thr : sq_thr), min_depth = f64(0.01);
  F64 E[9], R[9], t[3];
  splat_all<9>(essential, E);
  splat_all<9>(Rm, R);
  splat_all<3>(tv, t);
  F64 score = zero;
  size_t count = 0, n_near = 0;
  Rows<4> rows;
  for (size_t i = 0; i < n; i += 4) {
    const M64 here = rows.at(pts, n, i);
    F64 p[4];
    columns4(rows.p, 4, p);
    const Sampson s = sampson(E, p);
    const F64 c2 = s.C * s.C;
    M64 near = here & (c2 < near_thr * s.D);
    int in_bits = 0, near_bits = bits(near);
    if (near_bits) {
      // The cheirality test of check_cheirality on rays of any length, multiplied by its denominators.
      const F64 q1 = p[0] * p[0] + p[1] * p[1] + one, q2 = p[2] * p[2] + p[3] * p[3] + one;
      const F64 r0 = R[0] * p[0] + R[1] * p[1] + R[2];
      const F64 r1 = R[3] * p[0] + R[4] * p[1] + R[5];
      const F64 r2 = R[6] * p[0] + R[7] * p[1] + R[8];
      const F64 a = r0 * p[2] + r1 * p[3] + r2;
      const F64 d1 = r0 * t[0] + r1 * t[1] + r2 * t[2];
      const F64 d2 = p[2] * t[0] + p[3] * t[1] + t[2];
      const F64 limit = min_depth * (q1 * q2 - a * a);
      near &= ((a * d2 - d1 * q2) * vsqrt(q1) > limit) & ((d2 * q1 - a * d1) * vsqrt(q2) > limit);
      const M64 in = near & (c2 < thr * s.D);
      score += sel(here, sel(in, c2 * inv / s.D, one), zero);
      in_bits = bits(in);
      if (out->near) {
        near_bits = bits(near);
        append<4>(out->near, n_near, rows.p, near_bits, n - i < 4 ? static_cast<int>(n - i) : 4);
        n_near += bit_count(near_bits);
      }
    } else {
      score += sel(here, one, zero);
    }
    count += bit_count(in_bits);
    if (out->inliers) write_mask(out->inliers, i, n, in_bits);
  }
  out->n_inliers = count;
  out->n_near = n_near;
  return sum(score);
}

double normal_relpose_lanes(const double* essential, const double* dEm, const double* pts, size_t n, double sq_thr,
                            double* JtJ, double* Jtr) {
  const F64 zero = f64(0.0), one = f64(1.0), thr = f64(sq_thr), inv = f64(1.0 / sq_thr);
  F64 E[9], dE[45], H[15], g[5], cost = zero;
  splat_all<9>(essential, E);
  splat_all<45>(dEm, dE);
  JPO_EACH(i, 0, 15) H[i] = zero; JPO_END;
  JPO_EACH(i, 0, 5) g[i] = zero; JPO_END;
  Rows<4> rows;
  for (size_t i = 0; i < n; i += 4) {
    const M64 here = rows.at(pts, n, i);
    F64 p[4];
    columns4(rows.p, 4, p);
    const Sampson s = sampson(E, p);
    const F64 c2 = s.C * s.C;
    const M64 in = here & (c2 < thr * s.D);
    const F64 inv_d = one / sel(in, s.D, one);
    const F64 w = sel(in, inv, zero);
    cost += sel(here, sel(in, c2 * inv_d * inv, one), zero);
    // r = C / sqrt(D) and its derivative by the nine entries of E.
    const F64 isd = vsqrt(inv_d);
    const F64 r = s.C * isd, c = r * inv_d;
    const F64 u0 = p[2] * isd - c * s.a0, u1 = p[3] * isd - c * s.a1;
    const F64 v0 = c * s.b0, v1 = c * s.b1;
    F64 d[9];
    d[0] = p[0] * u0 - v0 * p[2];
    d[1] = p[1] * u0 - v1 * p[2];
    d[2] = u0;
    d[3] = p[0] * u1 - v0 * p[3];
    d[4] = p[1] * u1 - v1 * p[3];
    d[5] = u1;
    d[6] = p[0] * isd - v0;
    d[7] = p[1] * isd - v1;
    d[8] = isd;
    F64 J[5], wJ[5];
    JPO_EACH(k, 0, 5)
      const F64* e = dE + 9 * k;
      const F64 x = e[0] * d[0] + e[1] * d[1] + e[2] * d[2] + e[3] * d[3];
      const F64 y = e[4] * d[4] + e[5] * d[5] + e[6] * d[6] + e[7] * d[7] + e[8] * d[8];
      J[k] = x + y;
      wJ[k] = J[k] * w;
      g[k] += wJ[k] * r;
    JPO_END;
    JPO_EACH(k, 0, 5)
      constexpr int kk = decltype(k)::value;
      JPO_EACH(l, kk, 5) H[kk * 5 - kk * (kk - 1) / 2 + l - kk] += wJ[kk] * J[l]; JPO_END;
    JPO_END;
  }
  int at = 0;
  for (int k = 0; k < 5; ++k) {
    Jtr[k] = sum(g[k]);
    for (int l = k; l < 5; ++l) JtJ[5 * k + l] = JtJ[5 * l + k] = sum(H[at++]);
  }
  return sum(cost);
}

// ---- absolute pose ----

struct Camera {
  F64 fx, fy, cx, cy, k[4];
};
JPO_INLINE Camera splat_camera(const ImageModel& m) {
  Camera c = {f64(m.fx), f64(m.fy), f64(m.cx), f64(m.cy), {}};
  splat_all<4>(m.k, c.k);
  return c;
}

JPO_INLINE Camera unit_camera() {
  const F64 zero = f64(0.0), one = f64(1.0);
  return {one, one, zero, zero, {zero, zero, zero, zero}};
}

// The image point of a camera-frame point and, with Derivatives, its 2x3 Jacobian. Returns where the
// point has an image.
template <ImageModel::Kind Kind, bool Derivatives>
JPO_INLINE M64 project(const Camera& cam, const F64 Z[3], F64* px, F64* py, F64* J) {
  const F64 zero = f64(0.0), one = f64(1.0), two = f64(2.0);
  if constexpr (Kind == ImageModel::kFisheye) {
    const F64 xx = Z[0] * Z[0] + Z[1] * Z[1];
    const F64 r = vsqrt(xx);
    // On the optical axis the image is that of a pinhole.
    const M64 axis = (r < f64(1e-12) * vabs(Z[2])) | (r <= zero);
    const M64 ok = ~axis | (Z[2] > zero);
    F64 th;
    for (int l = 0; l < kLanes; ++l) th[l] = std::atan2(r[l], Z[2][l]);
    const F64 t2 = th * th;
    const F64 iz = one / sel(axis, Z[2], one), ir = one / sel(axis, one, r);
    const F64 td = th * (one + t2 * (cam.k[0] + t2 * (cam.k[1] + t2 * (cam.k[2] + t2 * cam.k[3]))));
    const F64 sc = sel(axis, iz, td * ir);
    *px = cam.fx * (Z[0] * sc) + cam.cx;
    *py = cam.fy * (Z[1] * sc) + cam.cy;
    if constexpr (Derivatives) {
      const F64 dtd = one + t2 * (f64(3.0) * cam.k[0] +
                                  t2 * (f64(5.0) * cam.k[1] + t2 * (f64(7.0) * cam.k[2] + t2 * f64(9.0) * cam.k[3])));
      const F64 inv_q = one / sel(axis, one, xx + Z[2] * Z[2]);
      // d(sc)/dr / r and d(sc)/dZ.
      const F64 dr = sel(axis, zero, (dtd * Z[2] * inv_q - sc) * ir * ir);
      const F64 dz = sel(axis, -(iz * iz), -(dtd * inv_q));
      const F64 xy = Z[0] * Z[1] * dr;
      J[0] = cam.fx * (sc + Z[0] * Z[0] * dr);
      J[1] = cam.fx * xy;
      J[2] = cam.fx * (Z[0] * dz);
      J[3] = cam.fy * xy;
      J[4] = cam.fy * (sc + Z[1] * Z[1] * dr);
      J[5] = cam.fy * (Z[1] * dz);
    }
    return ok;
  } else {
    const M64 ok = Z[2] > zero;
    const F64 iz = one / sel(ok, Z[2], one);
    const F64 u = Z[0] * iz, v = Z[1] * iz;
    const F64 fxi = cam.fx * iz, fyi = cam.fy * iz;
    if constexpr (Kind == ImageModel::kPlain) {
      *px = cam.fx * u + cam.cx;
      *py = cam.fy * v + cam.cy;
      if constexpr (Derivatives) {
        J[0] = fxi;
        J[1] = zero;
        J[2] = -(fxi * u);
        J[3] = zero;
        J[4] = fyi;
        J[5] = -(fyi * v);
      }
    } else {
      const F64 uu = u * u, vv = v * v, uv = u * v, r2 = uu + vv;
      const F64 k1 = cam.k[0], k2 = cam.k[1], p1 = two * cam.k[2], p2 = two * cam.k[3];
      const F64 s = one + r2 * (k1 + k2 * r2);
      const F64 ud = u * s + p1 * uv + cam.k[3] * (r2 + two * uu);
      const F64 vd = v * s + p2 * uv + cam.k[2] * (r2 + two * vv);
      *px = cam.fx * ud + cam.cx;
      *py = cam.fy * vd + cam.cy;
      if constexpr (Derivatives) {
        const F64 ds = two * (k1 + two * k2 * r2), three = f64(3.0);
        const F64 j00 = s + uu * ds + p1 * v + three * p2 * u;
        const F64 j01 = uv * ds + p1 * u + p2 * v;
        const F64 j11 = s + vv * ds + p2 * u + three * p1 * v;
        J[0] = fxi * j00;
        J[1] = fxi * j01;
        J[2] = -(fxi * (j00 * u + j01 * v));
        J[3] = fyi * j01;
        J[4] = fyi * j11;
        J[5] = -(fyi * (j01 * u + j11 * v));
      }
    }
    return ok;
  }
}

// Points as rows x y X Y Z.
struct JoinedPoints {
  const double* pts;
  Rows<5> rows;
  JPO_INLINE_MEMBER M64 at(size_t n, size_t i, F64 xy[2], F64 X[3]) {
    const M64 here = rows.at(pts, n, i);
    F64 c[4];
    columns4(rows.p, 5, c);
    xy[0] = c[0];
    xy[1] = c[1];
    X[0] = c[2];
    X[1] = c[3];
    X[2] = column(rows.p, 5, 4);
    return here;
  }
  JPO_INLINE_MEMBER void append_near(const ScoreOutput& out, size_t count, int m, int lanes) const {
    append<5>(out.near, count, rows.p, m, lanes);
  }
};
// Points as two arrays, x y and X Y Z.
struct SplitPoints {
  const double *xy_, *xyz_;
  Rows<2> image;
  Rows<3> world;
  JPO_INLINE_MEMBER M64 at(size_t n, size_t i, F64 xy[2], F64 X[3]) {
    const M64 here = image.at(xy_, n, i);
    world.at(xyz_, n, i);
    JPO_EACH(c, 0, 2) xy[c] = column(image.p, 2, c); JPO_END;
    JPO_EACH(c, 0, 3) X[c] = column(world.p, 3, c); JPO_END;
    return here;
  }
  JPO_INLINE_MEMBER void append_near(const ScoreOutput& out, size_t count, int m, int lanes) const {
    append<2>(out.near, count, image.p, m, lanes);
    append<3>(out.near_xyz, count, world.p, m, lanes);
  }
};

JPO_INLINE void rotate(const F64 R[9], const F64 X[3], F64 Y[3]) {
  JPO_EACH(r, 0, 3) Y[r] = R[3 * r] * X[0] + R[3 * r + 1] * X[1] + R[3 * r + 2] * X[2]; JPO_END;
}

template <ImageModel::Kind Kind, class Points>
double score_absolute_lanes(const double* Rm, const double* tv, const Camera& c, Points points, size_t n,
                            double sq_thr, ScoreOutput* out) {
  const F64 zero = f64(0.0), one = f64(1.0), thr = f64(sq_thr), inv = f64(1.0 / sq_thr);
  const F64 near_thr = f64(out->near_sq_thr);
  F64 R[9], t[3];
  splat_all<9>(Rm, R);
  splat_all<3>(tv, t);
  F64 score = zero;
  size_t count = 0, n_near = 0;
  for (size_t i = 0; i < n; i += 4) {
    F64 xy[2], X[3], Z[3], px, py;
    const M64 here = points.at(n, i, xy, X);
    rotate(R, X, Z);
    JPO_EACH(k, 0, 3) Z[k] += t[k]; JPO_END;
    const M64 ok = here & project<Kind, false>(c, Z, &px, &py, nullptr);
    const F64 d0 = px - xy[0], d1 = py - xy[1];
    const F64 r2 = d0 * d0 + d1 * d1;
    const M64 in = ok & (r2 < thr);
    score += sel(here, sel(in, r2 * inv, one), zero);
    const int in_bits = bits(in);
    count += bit_count(in_bits);
    if (out->inliers) write_mask(out->inliers, i, n, in_bits);
    if (out->near) {
      const int near_bits = bits(ok & (r2 < near_thr));
      if (near_bits) {
        points.append_near(*out, n_near, near_bits, n - i < 4 ? static_cast<int>(n - i) : 4);
        n_near += bit_count(near_bits);
      }
    }
  }
  out->n_inliers = count;
  out->n_near = n_near;
  return sum(score);
}

template <ImageModel::Kind Kind, class Points>
double normal_absolute_lanes(const double* Rm, const double* tv, const Camera& c, Points points, size_t n,
                             double sq_thr, double* JtJ, double* Jtr) {
  const F64 zero = f64(0.0), one = f64(1.0), thr = f64(sq_thr), inv = f64(1.0 / sq_thr);
  F64 R[9], t[3];
  splat_all<9>(Rm, R);
  splat_all<3>(tv, t);
  // With Y = R X and H = J^T J of the image point by the camera-frame point: the blocks of the normal
  // equations are [Y]x H [Y]x^T (rotation, upper triangle), [Y]x H and H (translation, upper triangle).
  F64 ww[6], wt[9], tt[6], gw[3], gt[3], cost = zero;
  JPO_EACH(i, 0, 6) ww[i] = zero, tt[i] = zero; JPO_END;
  JPO_EACH(i, 0, 9) wt[i] = zero; JPO_END;
  JPO_EACH(i, 0, 3) gw[i] = zero, gt[i] = zero; JPO_END;
  for (size_t i = 0; i < n; i += 4) {
    F64 xy[2], X[3], Y[3], Z[3], px, py, J[6];
    const M64 here = points.at(n, i, xy, X);
    rotate(R, X, Y);
    JPO_EACH(k, 0, 3) Z[k] = Y[k] + t[k]; JPO_END;
    const M64 ok = here & project<Kind, true>(c, Z, &px, &py, J);
    const F64 r0 = px - xy[0], r1 = py - xy[1];
    const F64 r2 = r0 * r0 + r1 * r1;
    const M64 in = ok & (r2 < thr);
    cost += sel(here, sel(in, r2 * inv, one), zero);
    const F64 w = sel(in, inv, zero);
    F64 wJ[6], H[9], g[3];
    JPO_EACH(k, 0, 6) wJ[k] = w * J[k]; JPO_END;
    if constexpr (Kind == ImageModel::kPlain) {
      H[0] = wJ[0] * J[0];
      H[1] = H[3] = zero;
      H[2] = H[6] = wJ[0] * J[2];
      H[4] = wJ[4] * J[4];
      H[5] = H[7] = wJ[4] * J[5];
      H[8] = wJ[2] * J[2] + wJ[5] * J[5];
      g[0] = wJ[0] * r0;
      g[1] = wJ[4] * r1;
      g[2] = wJ[2] * r0 + wJ[5] * r1;
    } else {
      H[0] = wJ[0] * J[0] + wJ[3] * J[3];
      H[1] = H[3] = wJ[0] * J[1] + wJ[3] * J[4];
      H[2] = H[6] = wJ[0] * J[2] + wJ[3] * J[5];
      H[4] = wJ[1] * J[1] + wJ[4] * J[4];
      H[5] = H[7] = wJ[1] * J[2] + wJ[4] * J[5];
      H[8] = wJ[2] * J[2] + wJ[5] * J[5];
      JPO_EACH(k, 0, 3) g[k] = wJ[k] * r0 + wJ[3 + k] * r1; JPO_END;
    }
    F64 M[9];
    JPO_EACH(k, 0, 3)
      M[k] = Y[1] * H[6 + k] - Y[2] * H[3 + k];
      M[3 + k] = Y[2] * H[k] - Y[0] * H[6 + k];
      M[6 + k] = Y[0] * H[3 + k] - Y[1] * H[k];
      gt[k] += g[k];
    JPO_END;
    JPO_EACH(k, 0, 9) wt[k] += M[k]; JPO_END;
    ww[0] += Y[1] * M[2] - Y[2] * M[1];
    ww[1] += Y[2] * M[0] - Y[0] * M[2];
    ww[2] += Y[0] * M[1] - Y[1] * M[0];
    ww[3] += Y[2] * M[3] - Y[0] * M[5];
    ww[4] += Y[0] * M[4] - Y[1] * M[3];
    ww[5] += Y[0] * M[7] - Y[1] * M[6];
    tt[0] += H[0];
    tt[1] += H[1];
    tt[2] += H[2];
    tt[3] += H[4];
    tt[4] += H[5];
    tt[5] += H[8];
    gw[0] += Y[1] * g[2] - Y[2] * g[1];
    gw[1] += Y[2] * g[0] - Y[0] * g[2];
    gw[2] += Y[0] * g[1] - Y[1] * g[0];
  }
  int at = 0;
  for (int a = 0; a < 3; ++a) {
    Jtr[a] = sum(gw[a]);
    Jtr[3 + a] = sum(gt[a]);
    for (int b = a; b < 3; ++b, ++at) {
      JtJ[6 * a + b] = JtJ[6 * b + a] = sum(ww[at]);
      JtJ[6 * (3 + a) + 3 + b] = JtJ[6 * (3 + b) + 3 + a] = sum(tt[at]);
    }
    for (int b = 0; b < 3; ++b) JtJ[6 * a + 3 + b] = JtJ[6 * (3 + b) + a] = sum(wt[3 * a + b]);
  }
  return sum(cost);
}

double score_abspose_lanes(const double* R, const double* t, const double* pts, size_t n, double sq_thr,
                           ScoreOutput* out) {
  return score_absolute_lanes<ImageModel::kPlain>(R, t, unit_camera(), JoinedPoints{pts, {}}, n, sq_thr, out);
}

double normal_abspose_lanes(const double* R, const double* t, const double* pts, size_t n, double sq_thr, double* JtJ,
                            double* Jtr) {
  return normal_absolute_lanes<ImageModel::kPlain>(R, t, unit_camera(), JoinedPoints{pts, {}}, n, sq_thr, JtJ, Jtr);
}

double score_pixels_lanes(const double* R, const double* t, const ImageModel& cam, const double* xy, const double* xyz,
                          size_t n, double sq_thr, ScoreOutput* out) {
  const SplitPoints p = {xy, xyz, {}, {}};
  const Camera c = splat_camera(cam);
  switch (cam.kind) {
    case ImageModel::kDistorted: return score_absolute_lanes<ImageModel::kDistorted>(R, t, c, p, n, sq_thr, out);
    case ImageModel::kFisheye: return score_absolute_lanes<ImageModel::kFisheye>(R, t, c, p, n, sq_thr, out);
    default: return score_absolute_lanes<ImageModel::kPlain>(R, t, c, p, n, sq_thr, out);
  }
}

double normal_pixels_lanes(const double* R, const double* t, const ImageModel& cam, const double* xy, const double* xyz,
                           size_t n, double sq_thr, double* JtJ, double* Jtr) {
  const SplitPoints p = {xy, xyz, {}, {}};
  const Camera c = splat_camera(cam);
  switch (cam.kind) {
    case ImageModel::kDistorted:
      return normal_absolute_lanes<ImageModel::kDistorted>(R, t, c, p, n, sq_thr, JtJ, Jtr);
    case ImageModel::kFisheye:
      return normal_absolute_lanes<ImageModel::kFisheye>(R, t, c, p, n, sq_thr, JtJ, Jtr);
    default: return normal_absolute_lanes<ImageModel::kPlain>(R, t, c, p, n, sq_thr, JtJ, Jtr);
  }
}

// ---- triangulation angle ----

size_t ray_angles_lanes(const double* Rm, const double* pts, size_t n, const uint8_t* inliers, double* out) {
  const F64 one = f64(1.0);
  F64 R[9];
  splat_all<9>(Rm, R);
  size_t count = 0;
  Rows<4> rows;
  for (size_t i = 0; i < n; i += 4) {
    rows.at(pts, n, i);
    F64 p[4];
    columns4(rows.p, 4, p);
    const F64 q1 = p[0] * p[0] + p[1] * p[1] + one, q2 = p[2] * p[2] + p[3] * p[3] + one;
    const F64 r0 = R[0] * p[0] + R[1] * p[1] + R[2];
    const F64 r1 = R[3] * p[0] + R[4] * p[1] + R[5];
    const F64 r2 = R[6] * p[0] + R[7] * p[1] + R[8];
    const F64 c0 = r1 - r2 * p[3], c1 = r2 * p[2] - r0, c2 = r0 * p[3] - r1 * p[2];
    const F64 d = vsqrt(q1 * q2) + (r0 * p[2] + r1 * p[3] + r2);
    const F64 dd = d * d;
    const F64 k = sel(dd > f64(0.0), (c0 * c0 + c1 * c1 + c2 * c2) / dd, f64(1e300));  // 0: opposite rays
    const int lanes = n - i < 4 ? static_cast<int>(n - i) : 4;
    for (int l = 0; l < lanes; ++l) {
      out[count] = k[l];
      count += !inliers || inliers[i + l] ? 1 : 0;
    }
  }
  return count;
}

}  // namespace

extern const PointLoops JPO_POINT_LOOPS = {score_relpose_lanes, normal_relpose_lanes, score_abspose_lanes,
                                           normal_abspose_lanes, score_pixels_lanes, normal_pixels_lanes,
                                           ray_angles_lanes};

}  // namespace jpo
