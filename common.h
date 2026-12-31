#ifndef COMMON_H
#define COMMON_H

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,   \
                    cudaGetErrorString(err));                                  \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// Deklaracje wariantow obliczen
void stencil_cpu_omp(const float* TAB, float* OUT, int N, int R);

__global__ void stencil_gpu_opt(const float* __restrict__ TAB,
                                float* __restrict__ OUT,
                                int N, int R);

__global__ void stencil_gpu_bad(const float* __restrict__ TAB,
                                float* __restrict__ OUT,
                                int N, int R);

// Funkcje pomocnicze
inline void fill_input(std::vector<float>& tab, int N) {
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            tab[static_cast<size_t>(i) * N + j] =
                sinf(0.013f * i) * cosf(0.017f * j) + 0.001f * ((i * 7 + j * 13) % 97);
        }
    }
}

inline bool verify_results(const float* ref, const float* test, int outN,
                           float& maxAbsErr, float& maxRelErr) {
    const long long total = 1LL * outN * outN;
    maxAbsErr = 0.0f;
    maxRelErr = 0.0f;
    for (long long idx = 0; idx < total; ++idx) {
        float a = ref[idx];
        float b = test[idx];
        float absErr = fabsf(a - b);
        float relErr = absErr / (fabsf(a) + 1e-6f);
        if (absErr > maxAbsErr) maxAbsErr = absErr;
        if (relErr > maxRelErr) maxRelErr = relErr;
    }
    return maxRelErr < 1e-4f || maxAbsErr < 1e-2f;
}

inline double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 0) ? 0.5 * (v[n / 2 - 1] + v[n / 2]) : v[n / 2];
}

#endif // COMMON_H
