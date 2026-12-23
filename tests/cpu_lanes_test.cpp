// The four-lane CPU code against plain scalar code: the solvers against kernels.inc, the loops over
// points against one point at a time, and the normal equations against numeric derivatives. Every build
// this processor can run is tested.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "backend/cpu/hypotheses.h"
#include "backend/cpu/kernels_cpu.h"
#include "backend/cpu/point_loops.h"
#include "cli/synth.h"
#include "core/geometry.h"

static int g_fail = 0;
#define CHECK(cond, ...)                 \
  do {                                   \
    if (!(cond)) {                       \
      ++g_fail;                          \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);          \
      std::printf("\n");                 \
    }                                    \
  } while (0)

using jposynth::Rng;

struct Build {
  const char* name;
  const jpo::CpuSolvers* solvers;
  const jpo::PointLoops* loops;
};

static double distance(const double* a, const double* b, int n, double sign) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += (a[i] - sign * b[i]) * (a[i] - sign * b[i]);
  return std::sqrt(s);
}

// Random samples: nearly every solution of the scalar solver is one of the lane solver's, and there are
// as many. Not all: a double root may be found by one and missed by the other.
static void test_solvers(const Build& b) {
  Rng rng(11);
  long reference = 0, ours = 0, matched = 0, reference3 = 0, ours3 = 0, matched3 = 0;
  for (int t = 0; t < 3000; ++t) {
    const int lanes = 1 + t % 4;
    double b1[60], b2[60], xs[36], Xs[36];
    for (int k = 0; k < 20; ++k) {
      double v[4];
      for (double& x : v) x = rng.uniform(-0.7, 0.7);
      const double n1 = std::sqrt(v[0] * v[0] + v[1] * v[1] + 1.0), n2 = std::sqrt(v[2] * v[2] + v[3] * v[3] + 1.0);
      const double p1[3] = {v[0] / n1, v[1] / n1, 1.0 / n1}, p2[3] = {v[2] / n2, v[3] / n2, 1.0 / n2};
      for (int d = 0; d < 3; ++d) {
        b1[3 * k + d] = p1[d];
        b2[3 * k + d] = p2[d];
        if (k < 12) {
          xs[3 * k + d] = p1[d];
          Xs[3 * k + d] = rng.uniform(-1.5, 1.5);
        }
      }
    }
    double E[360], P[192];
    int n5[4], n3[4];
    b.solvers->relpose_5pt(b1, b2, lanes, E, n5);
    b.solvers->p3p(xs, Xs, lanes, P, n3);
    for (int l = 0; l < lanes; ++l) {
      double e[90], p[48];
      const int k5 = jpo::kd::jpo_relpose_5pt(b1 + 15 * l, b2 + 15 * l, e);
      const int k3 = jpo::kd::jpo_p3p(xs + 9 * l, Xs + 9 * l, p);
      reference += k5;
      ours += n5[l];
      reference3 += k3;
      ours3 += n3[l];
      for (int s = 0; s < k5; ++s) {
        double best = 9.0;
        for (int u = 0; u < n5[l]; ++u)
          best = std::min({best, distance(E + 90 * l + 9 * u, e + 9 * s, 9, 1.0),
                           distance(E + 90 * l + 9 * u, e + 9 * s, 9, -1.0)});
        matched += best < 1e-4;
      }
      for (int s = 0; s < k3; ++s) {
        double best = 9.0;
        for (int u = 0; u < n3[l]; ++u) best = std::min(best, distance(P + 48 * l + 12 * u, p + 12 * s, 12, 1.0));
        matched3 += best < 1e-4;
      }
    }
  }
  std::printf("%s: five-point %ld solutions, scalar %ld, matched %ld; P3P %ld, %ld, %ld\n", b.name, ours, reference,
              matched, ours3, reference3, matched3);
  CHECK(reference > 10000 && matched > 0.999 * reference && std::labs(ours - reference) < 0.001 * reference,
        "%s: five-point solver", b.name);
  CHECK(reference3 > 3000 && matched3 > 0.999 * reference3 && std::labs(ours3 - reference3) <= 0.001 * reference3 + 1,
        "%s: P3P solver", b.name);
}

struct Expected {
  double score = 0.0;
  size_t inliers = 0;
  std::vector<uint8_t> mask;
  std::vector<size_t> near;
  // r2: squared error, or infinity for a point without one.
  void add(size_t i, double r2, double sq_thr) {
    const bool in = r2 < sq_thr;
    score += in ? r2 / sq_thr : 1.0;
    inliers += in;
    mask.push_back(in);
    if (r2 < 5.0 * sq_thr) near.push_back(i);
  }
};

static void compare(const char* what, const Expected& e, double score, const jpo::ScoreOutput& out,
                    const double* rows, int stride, const double* near) {
  CHECK(std::abs(score - e.score) < 1e-9 * (1.0 + e.score), "%s: score %.15g, expected %.15g", what, score, e.score);
  CHECK(out.n_inliers == e.inliers, "%s: %zu inliers, expected %zu", what, out.n_inliers, e.inliers);
  CHECK(std::equal(e.mask.begin(), e.mask.end(), out.inliers), "%s: inlier mask", what);
  CHECK(out.n_near == e.near.size(), "%s: %zu near points, expected %zu", what, out.n_near, e.near.size());
  for (size_t k = 0; k < std::min(out.n_near, e.near.size()); ++k)
    CHECK(std::equal(near + stride * k, near + stride * (k + 1), rows + stride * e.near[k]), "%s: near point %zu",
          what, k);
}

// J^T J and J^T r of residuals r(parameters), by central differences.
template <int N, class Residuals>
static void check_normal(const char* what, const double* JtJ, const double* Jtr, double inv, Residuals residuals) {
  std::vector<double> r0, up, down, J;
  double zero[N] = {};
  residuals(zero, &r0);
  const size_t m = r0.size();
  J.resize(m * N);
  for (int k = 0; k < N; ++k) {
    double d[N] = {};
    const double h = 1e-6;
    d[k] = h;
    residuals(d, &up);
    d[k] = -h;
    residuals(d, &down);
    for (size_t i = 0; i < m; ++i) J[N * i + k] = (up[i] - down[i]) / (2.0 * h);
  }
  double H[N * N] = {}, g[N] = {}, size_h = 0.0, size_g = 0.0, worst_h = 0.0, worst_g = 0.0;
  for (size_t i = 0; i < m; ++i)
    for (int a = 0; a < N; ++a) {
      g[a] += inv * J[N * i + a] * r0[i];
      for (int b = 0; b < N; ++b) H[N * a + b] += inv * J[N * i + a] * J[N * i + b];
    }
  for (int a = 0; a < N; ++a) {
    size_g = std::max(size_g, std::abs(g[a]));
    worst_g = std::max(worst_g, std::abs(g[a] - Jtr[a]));
    for (int b = 0; b < N; ++b) {
      size_h = std::max(size_h, std::abs(H[N * a + b]));
      worst_h = std::max(worst_h, std::abs(H[N * a + b] - JtJ[N * a + b]));
    }
  }
  // The gradient can cancel, so it is measured against the curvature too.
  CHECK(worst_h < 1e-5 * size_h, "%s: J^T J off by %.3g of %.3g", what, worst_h, size_h);
  CHECK(worst_g < 1e-5 * (size_g + std::sqrt(size_h)), "%s: J^T r off by %.3g of %.3g", what, worst_g, size_g);
}

static void test_relative(const Build& b) {
  Rng rng(21);
  for (int t = 0; t < 60; ++t) {
    const size_t n = t < 12 ? t : 20 + t;
    jpo::Pose pose;
    jposynth::random_rotation(rng, 30.0, pose.R);
    double len = 0.0;
    for (double& x : pose.t) x = rng.normal(), len += x * x;
    for (double& x : pose.t) x /= std::sqrt(len);
    std::vector<double> pts(4 * n);
    for (size_t i = 0; i < n; ++i) {
      const double z = i % 7 == 3 ? -4.0 : 4.0;  // some behind the cameras
      const double X[3] = {rng.uniform(-2, 2), rng.uniform(-2, 2), z + rng.uniform(-1, 1)};
      double Y[3];
      jposynth::apply(pose.R, pose.t, X, Y);
      pts[4 * i] = X[0] / X[2];
      pts[4 * i + 1] = X[1] / X[2];
      pts[4 * i + 2] = Y[0] / Y[2] + 0.003 * rng.normal();
      pts[4 * i + 3] = Y[1] / Y[2] + 0.003 * rng.normal();
    }
    const double sq_thr = 0.003 * 0.003;
    double E[9];
    jpo::essential_from_pose(pose, E);
    auto residual = [](const double* E, const double* p) {
      const double x1[3] = {p[0], p[1], 1.0}, x2[3] = {p[2], p[3], 1.0};
      double c = 0.0, d = 0.0;
      for (int r = 0; r < 3; ++r) {
        double a = 0.0, e = 0.0;
        for (int k = 0; k < 3; ++k) a += E[3 * r + k] * x1[k], e += E[3 * k + r] * x2[k];
        c += x2[r] * a;
        if (r < 2) d += a * a + e * e;
      }
      return c / std::sqrt(d);
    };
    Expected e;
    for (size_t i = 0; i < n; ++i) {
      const double* p = &pts[4 * i];
      const double r = residual(E, p);
      const double n1 = std::sqrt(p[0] * p[0] + p[1] * p[1] + 1.0), n2 = std::sqrt(p[2] * p[2] + p[3] * p[3] + 1.0);
      const double v1[3] = {p[0] / n1, p[1] / n1, 1.0 / n1}, v2[3] = {p[2] / n2, p[3] / n2, 1.0 / n2};
      e.add(i, jpo::check_cheirality(pose, v1, v2) ? r * r : INFINITY, sq_thr);
    }
    std::vector<double> near(4 * n + 1);
    std::vector<uint8_t> mask(n + 1);
    jpo::ScoreOutput out;
    out.inliers = mask.data();
    out.near = near.data();
    out.near_sq_thr = 5.0 * sq_thr;
    const double score = b.loops->score_relpose(E, pose.R, pose.t, pts.data(), n, sq_thr, &out);
    compare("relative pose", e, score, out, pts.data(), 4, near.data());

    // Five directions in the space of E stand in for the pose parameters.
    double dE[45], JtJ[25], Jtr[5];
    for (double& x : dE) x = rng.normal();
    const double wide = 1.0;  // every point an inlier: the truncation has no derivative
    const double cost = b.loops->normal_relpose(E, dE, pts.data(), n, wide, JtJ, Jtr);
    double expected = 0.0;
    for (size_t i = 0; i < n; ++i) expected += residual(E, &pts[4 * i]) * residual(E, &pts[4 * i]);
    CHECK(std::abs(cost - expected) < 1e-9 * (1.0 + expected), "relative pose: cost %.12g, %.12g", cost, expected);
    if (n > 0)
      check_normal<5>("relative pose", JtJ, Jtr, 1.0, [&](const double* d, std::vector<double>* r) {
        double M[9];
        for (int i = 0; i < 9; ++i) {
          M[i] = E[i];
          for (int k = 0; k < 5; ++k) M[i] += d[k] * dE[9 * k + i];
        }
        r->clear();
        for (size_t i = 0; i < n; ++i) r->push_back(residual(M, &pts[4 * i]));
      });

    // The angles between the rays.
    std::vector<double> t2(n + 1);
    const size_t count = b.loops->ray_angles(pose.R, pts.data(), n, mask.data(), t2.data());
    CHECK(count == e.inliers, "ray angles: %zu of %zu", count, e.inliers);
    for (size_t i = 0, k = 0; i < n; ++i) {
      if (!mask[i]) continue;
      const double *p = &pts[4 * i], x[3] = {p[0], p[1], 1.0}, zero[3] = {};
      double y[3];
      jposynth::apply(pose.R, zero, x, y);
      const double c[3] = {y[1] - y[2] * p[3], y[2] * p[2] - y[0], y[0] * p[3] - y[1] * p[2]};
      const double angle =
          std::atan2(std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]), y[0] * p[2] + y[1] * p[3] + y[2]);
      CHECK(std::abs(2.0 * std::atan(std::sqrt(t2[k])) - angle) < 1e-9, "ray angle %zu", i);
      ++k;
    }
  }
}

// model < 0: normalized coordinates.
static void test_absolute(const Build& b, int model) {
  Rng rng(31 + model);
  for (int t = 0; t < 40; ++t) {
    const size_t n = t < 12 ? t : 20 + t;
    jpo_camera cam = {};
    cam.model = JPO_PINHOLE;
    cam.params[0] = cam.params[1] = 1.0;
    if (model >= 0) cam = jposynth::make_camera(model, rng, 1600, 1200);
    const double noise = model >= 0 ? 2.0 : 0.002, sq_thr = noise * noise;
    jpo::Pose pose;
    jposynth::random_rotation(rng, 60.0, pose.R);
    for (double& x : pose.t) x = rng.normal();
    std::vector<double> xy(2 * n), xyz(3 * n), joined(5 * n);
    for (size_t i = 0; i < n; ++i) {
      double Z[3] = {rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), i % 7 == 3 ? -4.0 : 4.0 + rng.uniform(-1, 1)};
      if (i % 11 == 5) Z[0] = Z[1] = 0.0;  // on the optical axis, to rounding
      double u = 0.0, v = 0.0;
      jpo::camera_project(cam, Z, &u, &v);
      xy[2 * i] = u + noise * rng.normal();
      xy[2 * i + 1] = v + noise * rng.normal();
      for (int d = 0; d < 3; ++d) {
        xyz[3 * i + d] = 0.0;
        for (int k = 0; k < 3; ++k) xyz[3 * i + d] += pose.R[3 * k + d] * (Z[k] - pose.t[k]);
        joined[5 * i + 2 + d] = xyz[3 * i + d];
      }
      joined[5 * i] = xy[2 * i];
      joined[5 * i + 1] = xy[2 * i + 1];
    }
    auto image = [&](const jpo::Pose& at, size_t i, double* r) {
      double Z[3], u, v;
      jposynth::apply(at.R, at.t, &xyz[3 * i], Z);
      if (!jpo::camera_project(cam, Z, &u, &v)) return false;
      r[0] = u - xy[2 * i];
      r[1] = v - xy[2 * i + 1];
      return true;
    };
    Expected e;
    for (size_t i = 0; i < n; ++i) {
      double r[2];
      e.add(i, image(pose, i, r) ? r[0] * r[0] + r[1] * r[1] : INFINITY, sq_thr);
    }
    const jpo::ImageModel lens = jpo::image_model(cam);
    std::vector<double> near(5 * n + 1), near_xyz(3 * n + 1);
    std::vector<uint8_t> mask(n + 1);
    jpo::ScoreOutput out;
    out.inliers = mask.data();
    out.near = near.data();
    out.near_xyz = near_xyz.data();
    out.near_sq_thr = 5.0 * sq_thr;
    char what[64];
    std::snprintf(what, sizeof(what), "absolute pose, camera %d", model);
    double score;
    if (model < 0) {
      score = b.loops->score_abspose(pose.R, pose.t, joined.data(), n, sq_thr, &out);
      compare(what, e, score, out, joined.data(), 5, near.data());
    } else {
      score = b.loops->score_pixels(pose.R, pose.t, lens, xy.data(), xyz.data(), n, sq_thr, &out);
      compare(what, e, score, out, xy.data(), 2, near.data());
      compare(what, e, score, out, xyz.data(), 3, near_xyz.data());
    }

    double JtJ[36], Jtr[6];
    const double wide = 1e12, inv = 1.0 / wide;
    const double cost = model < 0 ? b.loops->normal_abspose(pose.R, pose.t, joined.data(), n, wide, JtJ, Jtr)
                                  : b.loops->normal_pixels(pose.R, pose.t, lens, xy.data(), xyz.data(), n, wide, JtJ, Jtr);
    std::vector<size_t> seen;
    double expected = 0.0;
    for (size_t i = 0; i < n; ++i) {
      double r[2];
      const bool ok = image(pose, i, r);
      expected += ok ? (r[0] * r[0] + r[1] * r[1]) * inv : 1.0;
      if (ok) seen.push_back(i);
    }
    CHECK(std::abs(cost - expected) < 1e-9 * (1.0 + expected), "%s: cost %.12g, %.12g", what, cost, expected);
    if (!seen.empty())
      check_normal<6>(what, JtJ, Jtr, inv, [&](const double* d, std::vector<double>* r) {
        jpo::Pose moved;
        double dR[9];
        jpo::rotmat_exp(d, dR);
        jpo::mat3_mul(dR, pose.R, moved.R);
        for (int k = 0; k < 3; ++k) moved.t[k] = pose.t[k] + d[3 + k];
        r->clear();
        for (size_t i : seen) {
          double v[2] = {};
          image(moved, i, v);
          r->insert(r->end(), v, v + 2);
        }
      });
  }
}

int main() {
  std::vector<Build> builds = {{"baseline", &jpo::kCpuSolversBase, &jpo::kPointLoopsBase}};
#ifdef JPO_HAVE_AVX2_BUILD
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
    builds.push_back({"AVX2", &jpo::kCpuSolversAvx2, &jpo::kPointLoopsAvx2});
#endif
  for (const Build& b : builds) {
    test_solvers(b);
    test_relative(b);
    for (int model = -1; model <= JPO_OPENCV_FISHEYE; ++model) test_absolute(b, model);
  }
  std::printf(g_fail ? "%d failures\n" : "cpu lanes: all passed\n", g_fail);
  return g_fail ? 1 : 0;
}
