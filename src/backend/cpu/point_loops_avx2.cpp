// point_loops.inc for x86-64 with AVX2 and FMA (compile options in CMakeLists.txt). Runs only where the
// processor has both (geometry.cpp).
#define JPO_POINT_LOOPS kPointLoopsAvx2
#include "backend/cpu/point_loops.inc"
