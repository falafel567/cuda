#include "common.h"
#include <omp.h>

// -----------------------------------------------------------------------------
// Referencyjny program rownolegly na CPU (OpenMP)
// -----------------------------------------------------------------------------
void stencil_cpu_omp(const float* TAB, float* OUT, int N, int R) {
    const int outN = N - 2 * R;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < outN; ++i) {
        for (int j = 0; j < outN; ++j) {
            float sum = 0.0f;
            for (int u = -R; u <= R; ++u) {
                const int row = i + R + u;
                for (int v = -R; v <= R; ++v) {
                    sum += TAB[row * N + (j + R + v)];
                }
            }
            OUT[i * outN + j] = sum;
        }
    }
}
