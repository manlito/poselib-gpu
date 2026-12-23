// The host's loops over the points of one problem: scores, the normal equations of the refinement and
// the triangulation angles, in double, four points at a time (point_loops.inc). Built like the
// hypotheses: once for the baseline instruction set and on x86-64 once more for AVX2 and FMA.
#pragma once

#include <cstddef>
#include <cstdint>

#include "jpo/jpo.h"

namespace jpo {

// How a camera-frame point becomes an image point: (u, v) = (X, Y) / Z, distorted, times f plus c.
// The defaults leave (u, v) as it is.
struct ImageModel {
  enum Kind { kPlain, kDistorted, kFisheye };
  Kind kind = kPlain;
  double fx = 1.0, fy = 1.0, cx = 0.0, cy = 0.0;
  double k[4] = {};  // distorted: k1 k2 p1 p2; fisheye: k1 k2 k3 k4
};
ImageModel image_model(const jpo_camera& cam);

// What a score writes next to its value; null pointers are skipped. `near` gets the points whose error is
// below near_sq_thr, in order, and needs room for all n points.
struct ScoreOutput {
  size_t n_inliers = 0;
  uint8_t* inliers = nullptr;
  double near_sq_thr = 0.0;
  double* near = nullptr;      // whole points
  double* near_xyz = nullptr;  // pixels only: near takes xy, near_xyz the world points
  size_t n_near = 0;
};

// Scores are truncated sums in units of sq_thr. The normal equations sum over the points with an error
// below sq_thr; J^T J is full, not only its upper triangle, and the return value is the score.
struct PointLoops {
  // Sampson error, points x1 y1 x2 y2; a point that fails cheirality is an outlier. `essential` = [t]x R.
  double (*score_relpose)(const double* essential, const double* R, const double* t, const double* pts, size_t n,
                          double sq_thr, ScoreOutput* out);
  // dE: the derivatives of E by the five parameters, 9 each. No cheirality test.
  double (*normal_relpose)(const double* essential, const double* dE, const double* pts, size_t n, double sq_thr,
                           double* JtJ, double* Jtr);
  // Points x y X Y Z, error on the normalized image plane.
  double (*score_abspose)(const double* R, const double* t, const double* pts, size_t n, double sq_thr,
                          ScoreOutput* out);
  // The pose moves as R <- exp(w) R, t <- t + d; the parameters are (w, d).
  double (*normal_abspose)(const double* R, const double* t, const double* pts, size_t n, double sq_thr, double* JtJ,
                           double* Jtr);
  // The same through a camera model.
  double (*score_pixels)(const double* R, const double* t, const ImageModel& cam, const double* xy, const double* xyz,
                         size_t n, double sq_thr, ScoreOutput* out);
  double (*normal_pixels)(const double* R, const double* t, const ImageModel& cam, const double* xy, const double* xyz,
                          size_t n, double sq_thr, double* JtJ, double* Jtr);
  // tan^2(angle / 2) between the two rays of each inlier (all points if inliers is null); returns how many.
  size_t (*ray_angles)(const double* R, const double* pts, size_t n, const uint8_t* inliers, double* out);
};

extern const PointLoops kPointLoopsBase;
#ifdef JPO_HAVE_AVX2_BUILD
extern const PointLoops kPointLoopsAvx2;
#endif

// The build for this processor.
const PointLoops& point_loops();

}  // namespace jpo
