// hypotheses.inc for x86-64 with AVX2 and FMA (compile options in CMakeLists.txt). Runs only where the
// processor has both (cpu_backend.cpp).
#define JPO_HYPOTHESES kCpuHypothesesAvx2
#define JPO_SOLVERS kCpuSolversAvx2
#include "backend/cpu/hypotheses.inc"
