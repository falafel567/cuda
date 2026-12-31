#include "common.h"
#include <omp.h>
#include <string>

int main(int argc, char** argv) {
    // Uzycie: ./stencil N R BS [reps=5] [verify=1] [mode=all|opt|bad|cpu] [csv=0|1]
    int N = (argc > 1) ? atoi(argv[1]) : 1024;
    int R = (argc > 2) ? atoi(argv[2]) : 4;
    int BS = (argc > 3) ? atoi(argv[3]) : 32;
    int reps = (argc > 4) ? atoi(argv[4]) : 5;
    int doVerify = (argc > 5) ? atoi(argv[5]) : 1;
    std::string mode = (argc > 6) ? argv[6] : "all";
    int csvOut = (argc > 7) ? atoi(argv[7]) : 0;

    if (N <= 2 * R) {
        fprintf(stderr, "Blad: N (%d) musi byc > 2*R (%d)\n", N, 2 * R);
        return 1;
    }
    if (BS != 16 && BS != 32) {
        fprintf(stderr, "Blad: BS powinien wynosic 16 lub 32\n");
        return 1;
    }

    const int outN = N - 2 * R;
    const size_t inBytes = static_cast<size_t>(N) * N * sizeof(float);
    const size_t outBytes = static_cast<size_t>(outN) * outN * sizeof(float);

    const double flopsPerOut = static_cast<double>((2 * R + 1) * (2 * R + 1) - 1);
    const double totalFlops = static_cast<double>(outN) * outN * flopsPerOut;

    const double globalLoadsPerBlock = static_cast<double>((BS + 2 * R) * (BS + 2 * R));
    const double globalStoresPerBlock = static_cast<double>(BS * BS);
    const double flopsPerBlock = static_cast<double>(BS * BS) * flopsPerOut;
    const double cgma = flopsPerBlock / (globalLoadsPerBlock + globalStoresPerBlock);

    std::vector<float> h_TAB(static_cast<size_t>(N) * N);
    std::vector<float> h_CPU(static_cast<size_t>(outN) * outN, 0.0f);
    std::vector<float> h_OPT(static_cast<size_t>(outN) * outN, 0.0f);
    std::vector<float> h_BAD(static_cast<size_t>(outN) * outN, 0.0f);

    fill_input(h_TAB, N);

    double cpuTimeSec = 0.0;
    if (mode == "all" || mode == "cpu" || doVerify) {
        std::vector<double> times;
        int cpuReps = (mode == "cpu" || mode == "all") ? reps : 1;
        for (int r = 0; r < cpuReps; ++r) {
            double t0 = omp_get_wtime();
            stencil_cpu_omp(h_TAB.data(), h_CPU.data(), N, R);
            double t1 = omp_get_wtime();
            times.push_back(t1 - t0);
        }
        cpuTimeSec = median(times);
    }

    float *d_TAB = nullptr, *d_OUT = nullptr;
    if (mode != "cpu") {
        CUDA_CHECK(cudaMalloc(&d_TAB, inBytes));
        CUDA_CHECK(cudaMalloc(&d_OUT, outBytes));
        CUDA_CHECK(cudaMemcpy(d_TAB, h_TAB.data(), inBytes, cudaMemcpyHostToDevice));
    }

    dim3 block(BS, BS);
    dim3 grid((outN + BS - 1) / BS, (outN + BS - 1) / BS);

    const int tileW = BS + 2 * R;
    const int shStrideOpt = (tileW % 32 == 0) ? (tileW + 1) : tileW;
    const int shStrideBad = ((tileW + 31) / 32) * 32;
    const size_t shBytesOpt = static_cast<size_t>(tileW) * shStrideOpt * sizeof(float);
    const size_t shBytesBad = static_cast<size_t>(tileW) * shStrideBad * sizeof(float);

    cudaEvent_t start, stop;
    if (mode != "cpu") {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }

    auto bench_gpu = [&](bool isOpt, std::vector<float>& h_res) -> double {
        if (isOpt)
            stencil_gpu_opt<<<grid, block, shBytesOpt>>>(d_TAB, d_OUT, N, R);
        else
            stencil_gpu_bad<<<grid, block, shBytesBad>>>(d_TAB, d_OUT, N, R);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<double> times;
        for (int r = 0; r < reps; ++r) {
            CUDA_CHECK(cudaEventRecord(start));
            if (isOpt)
                stencil_gpu_opt<<<grid, block, shBytesOpt>>>(d_TAB, d_OUT, N, R);
            else
                stencil_gpu_bad<<<grid, block, shBytesBad>>>(d_TAB, d_OUT, N, R);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms / 1000.0);
        }

        if (doVerify) {
            CUDA_CHECK(cudaMemcpy(h_res.data(), d_OUT, outBytes, cudaMemcpyDeviceToHost));
        }
        return median(times);
    };

    double optTimeSec = 0.0, badTimeSec = 0.0;
    if (mode == "all" || mode == "opt") optTimeSec = bench_gpu(true, h_OPT);
    if (mode == "all" || mode == "bad") badTimeSec = bench_gpu(false, h_BAD);

    if (csvOut) {
        if (cpuTimeSec > 0.0)
            printf("CPU_OMP,%d,%d,%d,%d,%.9f,%.4f,%.4f,OK\n", N, R, BS, outN, cpuTimeSec, (totalFlops / cpuTimeSec) / 1e9, cgma);
        if (optTimeSec > 0.0) {
            float absE = 0.0f, relE = 0.0f;
            const char* status = doVerify ? (verify_results(h_CPU.data(), h_OPT.data(), outN, absE, relE) ? "OK" : "FAIL") : "SKIP";
            printf("GPU_OPT,%d,%d,%d,%d,%.9f,%.4f,%.4f,%s\n", N, R, BS, outN, optTimeSec, (totalFlops / optTimeSec) / 1e9, cgma, status);
        }
        if (badTimeSec > 0.0) {
            float absE = 0.0f, relE = 0.0f;
            const char* status = doVerify ? (verify_results(h_CPU.data(), h_BAD.data(), outN, absE, relE) ? "OK" : "FAIL") : "SKIP";
            printf("GPU_BAD,%d,%d,%d,%d,%.9f,%.4f,%.4f,%s\n", N, R, BS, outN, badTimeSec, (totalFlops / badTimeSec) / 1e9, cgma, status);
        }
    } else {
        printf("N=%d, R=%d, BS=%d, OUT=%dx%d, GRID=(%d,%d), shOpt=%zu B, shBad=%zu B, CGMA=%.3f\n",
               N, R, BS, outN, outN, grid.x, grid.y, shBytesOpt, shBytesBad, cgma);
        if (cpuTimeSec > 0.0)
            printf("CPU_OMP : %.6f s | %.3f GFLOP/s\n", cpuTimeSec, (totalFlops / cpuTimeSec) / 1e9);
        if (optTimeSec > 0.0) {
            printf("GPU_OPT : %.6f s | %.3f GFLOP/s", optTimeSec, (totalFlops / optTimeSec) / 1e9);
            if (doVerify) {
                float absE, relE;
                bool ok = verify_results(h_CPU.data(), h_OPT.data(), outN, absE, relE);
                printf(" | verify=%s (maxAbs=%.2e, maxRel=%.2e)", ok ? "OK" : "FAIL", absE, relE);
            }
            printf("\n");
        }
        if (badTimeSec > 0.0) {
            printf("GPU_BAD : %.6f s | %.3f GFLOP/s", badTimeSec, (totalFlops / badTimeSec) / 1e9);
            if (doVerify) {
                float absE, relE;
                bool ok = verify_results(h_CPU.data(), h_BAD.data(), outN, absE, relE);
                printf(" | verify=%s (maxAbs=%.2e, maxRel=%.2e)", ok ? "OK" : "FAIL", absE, relE);
            }
            printf("\n");
        }
    }

    if (mode != "cpu") {
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        CUDA_CHECK(cudaFree(d_TAB));
        CUDA_CHECK(cudaFree(d_OUT));
    }
    return 0;
}
