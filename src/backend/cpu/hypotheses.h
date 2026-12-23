// The CPU's inner loop: a run of hypotheses of one problem, solved four at a time in double and scored
// eight points at a time in float (hypotheses.inc). Built once for the baseline instruction set and,
// on x86-64, once more for AVX2 and FMA, chosen at run time.
#pragma once

#include <cstdint>

#include "backend/backend.h"

namespace jpo {

// The points of a batch: as given (samples are drawn from these) and as float columns for scoring.
// Relative: x1 y1 x2 y2 i1 i2 (i: 1 / the ray's length). Absolute: x y X Y Z.
struct CpuPoints {
  const double* pts = nullptr;
  const float* col[6] = {};
};

struct CpuBest {
  double score = kNoScore;
  uint32_t iter = 0;
  bool found = false;
  double model[12];
};

struct CpuHypotheses {
  // Iterations [iter0, iter0 + count) of `item`; `best` is replaced by a better one (earlier wins ties).
  void (*relative)(const CpuPoints& p, const RoundItem& item, uint32_t seed, uint32_t iter0, uint32_t count,
                   CpuBest* best);
  void (*absolute)(const CpuPoints& p, const RoundItem& item, uint32_t seed, uint32_t iter0, uint32_t count,
                   CpuBest* best);
};

extern const CpuHypotheses kCpuHypothesesBase;
#ifdef JPO_HAVE_AVX2_BUILD
extern const CpuHypotheses kCpuHypothesesAvx2;
#endif

// The five-point and P3P solvers on up to four samples, for the tests: n_solutions[lane], and the
// solutions of lane l at out[l * 90 + 9 * s] (E) or out[l * 48 + 12 * s] (R, t).
struct CpuSolvers {
  void (*relpose_5pt)(const double* b1, const double* b2, int n, double* E, int* n_solutions);
  void (*p3p)(const double* xs, const double* Xs, int n, double* P, int* n_solutions);
};
extern const CpuSolvers kCpuSolversBase;
#ifdef JPO_HAVE_AVX2_BUILD
extern const CpuSolvers kCpuSolversAvx2;
#endif

}  // namespace jpo
