#include "common.h"

// -----------------------------------------------------------------------------
// GPU - WARIANT 1 (EFEKTYWNY):
// - Pamiec globalna: dostep laczony (coalesced) - kolejne threadIdx.x czytaja
//   kolejne elementy w tym samym wierszu (stride = 1).
// - Pamiec wspoldzielona: bez konfliktow bankow - stride wiersza dobrany tak,
//   aby nie powodowac konfliktow (tileW + 1 jesli podzielny przez 32), a w
//   petli sumujacej sasiednie watki warpa czytaja kolejne banki 0..31.
// -----------------------------------------------------------------------------
__global__ void stencil_gpu_opt(const float* __restrict__ TAB,
                                float* __restrict__ OUT,
                                int N, int R) {
    extern __shared__ float sh[];

    const int BS = blockDim.x;
    const int outN = N - 2 * R;
    const int tileW = BS + 2 * R;
    const int shStride = (tileW % 32 == 0) ? (tileW + 1) : tileW;

    const int baseRow = blockIdx.y * BS;
    const int baseCol = blockIdx.x * BS;

    // Kolektywne, laczone (coalesced) ladowanie kafelka do pamieci wspoldzielonej
    for (int ty = threadIdx.y; ty < tileW; ty += blockDim.y) {
        const int gRow = baseRow + ty;
        if (gRow < N) {
            for (int tx = threadIdx.x; tx < tileW; tx += blockDim.x) {
                const int gCol = baseCol + tx;
                if (gCol < N) {
                    sh[ty * shStride + tx] = TAB[gRow * N + gCol];
                }
            }
        }
    }
    __syncthreads();

    const int outRow = baseRow + threadIdx.y;
    const int outCol = baseCol + threadIdx.x;

    if (outRow < outN && outCol < outN) {
        float sum = 0.0f;
        const int kSize = 2 * R + 1;
        for (int u = 0; u < kSize; ++u) {
            const float* shRow = &sh[(threadIdx.y + u) * shStride + threadIdx.x];
            for (int v = 0; v < kSize; ++v) {
                sum += shRow[v];
            }
        }
        OUT[outRow * outN + outCol] = sum;
    }
}
