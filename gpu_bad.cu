#include "common.h"

// -----------------------------------------------------------------------------
// GPU - WARIANT 2 (NIEEFEKTYWNY):
// - Pamiec globalna: dostep nielaczony (uncoalesced) - zamienione role
//   threadIdx.x i threadIdx.y powoduje skok o N miedzy sasiednimi watkami
//   warpa (do 32 osobnych transakcji pamieci globalnej).
// - Pamiec wspoldzielona: konflikty bankow (32-way bank conflict) - dane sa
//   zapisywane i odczytywane w ukladzie transponowanym z krokiem shStride
//   bedacym wielokrotnoscia 32.
// -----------------------------------------------------------------------------
__global__ void stencil_gpu_bad(const float* __restrict__ TAB,
                                float* __restrict__ OUT,
                                int N, int R) {
    extern __shared__ float sh[];

    const int BS = blockDim.x;
    const int outN = N - 2 * R;
    const int tileW = BS + 2 * R;
    const int shStride = ((tileW + 31) / 32) * 32;

    const int baseRow = blockIdx.y * BS;
    const int baseCol = blockIdx.x * BS;

    // Celowo nielaczone (strided) ladowanie z pamieci globalnej
    for (int tx = threadIdx.y; tx < tileW; tx += blockDim.y) {
        const int gCol = baseCol + tx;
        if (gCol < N) {
            for (int ty = threadIdx.x; ty < tileW; ty += blockDim.x) {
                const int gRow = baseRow + ty;
                if (gRow < N) {
                    // Zapis transponowany z krokiem 32*k -> 32-way bank conflict
                    sh[tx * shStride + ty] = TAB[gRow * N + gCol];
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
        // Odczyt transponowany z krokiem 32*k -> 32-way bank conflict, wynik poprawny (OK)
        for (int u = 0; u < kSize; ++u) {
            for (int v = 0; v < kSize; ++v) {
                sum += sh[(threadIdx.x + v) * shStride + (threadIdx.y + u)];
            }
        }
        OUT[outRow * outN + outCol] = sum;
    }
}
