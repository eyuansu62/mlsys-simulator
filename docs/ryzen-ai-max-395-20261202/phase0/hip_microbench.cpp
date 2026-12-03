// Phase-0 microbenchmarks for the Radeon 8060S iGPU (gfx1151, Strix Halo).
// Sections: bw | gemm | launch | sustained
// Build: /opt/rocm/bin/hipcc -O3 -o bin_hipmb hip_microbench.cpp -lhipblas -lamdhip64
#include <hip/hip_runtime.h>
#define HIPBLAS_USE_HIP_HALF
#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CK(x)                                                            \
    do {                                                                 \
        hipError_t e_ = (x);                                             \
        if (e_ != hipSuccess) {                                          \
            printf("HIP error %s at line %d\n", hipGetErrorString(e_),   \
                   __LINE__);                                            \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

#define CKB(x)                                                           \
    do {                                                                 \
        hipblasStatus_t s_ = (x);                                        \
        if (s_ != HIPBLAS_STATUS_SUCCESS) {                              \
            printf("hipblas error %d at line %d\n", (int)s_, __LINE__);  \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

static double now_s() {
    auto t = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t.time_since_epoch()).count();
}

__global__ void copy_kernel(const float4 *__restrict__ in, float4 *__restrict__ out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    for (; i < n; i += stride) out[i] = in[i];
}

__global__ void tiny_kernel(float *x) {
    if (threadIdx.x == 0) x[0] += 1.0f;
}

static void device_info() {
    hipDeviceProp_t prop;
    CK(hipGetDeviceProperties(&prop, 0));
    printf("device: %s\n", prop.name);
    printf("gcn arch: %s\n", prop.gcnArchName);
    printf("total_global_mem_bytes: %llu (%.2f GiB)\n",
           (unsigned long long)prop.totalGlobalMem, prop.totalGlobalMem / 1073741824.0);
    printf("num_cu: %d, clock_rate_khz: %d, memory_clock_khz: %d, mem_bus_width: %d\n",
           prop.multiProcessorCount, prop.clockRate / 1000, prop.memoryClockRate / 1000,
           prop.memoryBusWidth);
    printf("l2_cache_kb: %d\n", prop.l2CacheSize / 1024);
}

static void bw_section() {
    device_info();
    const size_t d2d_bytes = 4ULL << 30; // 4 GiB
    const size_t h2d_bytes = 1ULL << 30; // 1 GiB
    const int iters = 10;

    // D2D device kernel copy
    float4 *din, *dout;
    CK(hipMalloc(&din, d2d_bytes));
    CK(hipMalloc(&dout, d2d_bytes));
    CK(hipMemcpy(din, std::vector<float>(d2d_bytes / 4, 1.0f).data(), d2d_bytes,
                 hipMemcpyHostToDevice));
    long n4 = d2d_bytes / 16;
    int threads = 256, blocks = 8192;
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    double best = 0.0;
    for (int it = 0; it < iters; it++) {
        CK(hipEventRecord(e0));
        copy_kernel<<<blocks, threads>>>(din, dout, n4);
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms;
        CK(hipEventElapsedTime(&ms, e0, e1));
        double gbs = 2.0 * (double)d2d_bytes / (ms / 1000.0) / 1e9;
        best = std::max(best, gbs);
    }
    printf("d2d_kernel_copy GB/s: %.2f (4 GiB, best of %d)\n", best, iters);

    // D2D hipMemcpy (SDMA path)
    best = 0.0;
    for (int it = 0; it < iters; it++) {
        CK(hipEventRecord(e0));
        CK(hipMemcpy(dout, din, d2d_bytes, hipMemcpyDeviceToDevice));
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms;
        CK(hipEventElapsedTime(&ms, e0, e1));
        double gbs = 2.0 * (double)d2d_bytes / (ms / 1000.0) / 1e9;
        best = std::max(best, gbs);
    }
    printf("d2d_hipmemcpy GB/s: %.2f (4 GiB, best of %d)\n", best, iters);

    // H2D / D2H through the unified pool
    std::vector<float> hbuf(h2d_bytes / 4, 2.0f);
    float *dbuf;
    CK(hipMalloc(&dbuf, h2d_bytes));
    best = 0.0;
    for (int it = 0; it < iters; it++) {
        CK(hipEventRecord(e0));
        CK(hipMemcpy(dbuf, hbuf.data(), h2d_bytes, hipMemcpyHostToDevice));
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms;
        CK(hipEventElapsedTime(&ms, e0, e1));
        double gbs = (double)h2d_bytes / (ms / 1000.0) / 1e9;
        best = std::max(best, gbs);
    }
    printf("h2d GB/s: %.2f (1 GiB pageable, best of %d)\n", best, iters);
    best = 0.0;
    for (int it = 0; it < iters; it++) {
        CK(hipEventRecord(e0));
        CK(hipMemcpy(hbuf.data(), dbuf, h2d_bytes, hipMemcpyDeviceToHost));
        CK(hipEventRecord(e1));
        CK(hipEventSynchronize(e1));
        float ms;
        CK(hipEventElapsedTime(&ms, e0, e1));
        double gbs = (double)h2d_bytes / (ms / 1000.0) / 1e9;
        best = std::max(best, gbs);
    }
    printf("d2h GB/s: %.2f (1 GiB pageable, best of %d)\n", best, iters);

    CK(hipFree(din));
    CK(hipFree(dout));
    CK(hipFree(dbuf));
}

static void gemm_section() {
    device_info();
    hipblasHandle_t h;
    CKB(hipblasCreate(&h));
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    const int sizes[] = {2048, 4096, 8192, 16384};
    const int warm = 5, iters = 10;
    std::vector<float> A, B, C;
    std::vector<__half> HA, HB;
    for (int n : sizes) {
        // FP32
        A.resize((size_t)n * n, 1.0f);
        B.resize((size_t)n * n, 1.0f);
        C.resize((size_t)n * n, 0.0f);
        float *dA, *dB, *dC;
        CK(hipMalloc(&dA, A.size() * 4));
        CK(hipMalloc(&dB, B.size() * 4));
        CK(hipMalloc(&dC, C.size() * 4));
        CK(hipMemcpy(dA, A.data(), A.size() * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dB, B.data(), B.size() * 4, hipMemcpyHostToDevice));
        for (int it = 0; it < warm; it++) {
            const float alpha = 1.0f, beta = 0.0f;
            CKB(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
        }
        CK(hipStreamSynchronize(0));
        double best = 0.0;
        for (int it = 0; it < iters; it++) {
            const float alpha = 1.0f, beta = 0.0f;
            CK(hipEventRecord(e0));
            CKB(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            float ms;
            CK(hipEventElapsedTime(&ms, e0, e1));
            best = std::max(best, 2.0 * n * n * n / (ms / 1000.0) / 1e12);
        }
        printf("gemm_fp32 n=%d TFLOPS: %.2f (best of %d)\n", n, best, iters);
        CK(hipFree(dA));
        CK(hipFree(dB));
        CK(hipFree(dC));
        // FP16
        HA.resize((size_t)n * n, __half(1.0f));
        HB.resize((size_t)n * n, __half(1.0f));
        __half *dHA, *dHB, *dHC;
        CK(hipMalloc(&dHA, HA.size() * 2));
        CK(hipMalloc(&dHB, HB.size() * 2));
        CK(hipMalloc(&dHC, HA.size() * 2));
        CK(hipMemcpy(dHA, HA.data(), HA.size() * 2, hipMemcpyHostToDevice));
        CK(hipMemcpy(dHB, HB.data(), HB.size() * 2, hipMemcpyHostToDevice));
        for (int it = 0; it < warm; it++) {
            const __half alpha = __half(1.0f), beta = __half(0.0f);
            CKB(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dHA, n, dHB, n, &beta, dHC, n));
        }
        CK(hipStreamSynchronize(0));
        best = 0.0;
        for (int it = 0; it < iters; it++) {
            const __half alpha = __half(1.0f), beta = __half(0.0f);
            CK(hipEventRecord(e0));
            CKB(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dHA, n, dHB, n, &beta, dHC, n));
            CK(hipEventRecord(e1));
            CK(hipEventSynchronize(e1));
            float ms;
            CK(hipEventElapsedTime(&ms, e0, e1));
            best = std::max(best, 2.0 * n * n * n / (ms / 1000.0) / 1e12);
        }
        printf("gemm_fp16 n=%d TFLOPS: %.2f (best of %d)\n", n, best, iters);
        CK(hipFree(dHA));
        CK(hipFree(dHB));
        CK(hipFree(dHC));
    }
    CKB(hipblasDestroy(h));
}

static void launch_section() {
    device_info();
    float *d;
    CK(hipMalloc(&d, 256));
    const int iters = 20000;
    CK(hipStreamSynchronize(0));
    double t0 = now_s();
    for (int it = 0; it < iters; it++) tiny_kernel<<<1, 256>>>(d);
    CK(hipStreamSynchronize(0));
    double t1 = now_s();
    printf("tiny_kernel enqueue+exec us/launch: %.3f (%d launches)\n",
           (t1 - t0) * 1e6 / iters, iters);

    // small end-to-end op: 1024x1024 sgemm with per-op sync
    hipblasHandle_t h;
    CKB(hipblasCreate(&h));
    const int n = 1024;
    std::vector<float> A((size_t)n * n, 1.0f), B((size_t)n * n, 1.0f), C((size_t)n * n, 0.0f);
    float *dA, *dB, *dC;
    CK(hipMalloc(&dA, A.size() * 4));
    CK(hipMalloc(&dB, B.size() * 4));
    CK(hipMalloc(&dC, C.size() * 4));
    CK(hipMemcpy(dA, A.data(), A.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dB, B.data(), B.size() * 4, hipMemcpyHostToDevice));
    const float alpha = 1.0f, beta = 0.0f;
    for (int it = 0; it < 50; it++)
        CKB(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
    CK(hipStreamSynchronize(0));
    const int small_iters = 1000;
    t0 = now_s();
    for (int it = 0; it < small_iters; it++) {
        CKB(hipblasSgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
        CK(hipStreamSynchronize(0));
    }
    t1 = now_s();
    printf("small_gemm_1024 sync-e2e us/op: %.2f (%d ops)\n", (t1 - t0) * 1e6 / small_iters,
           small_iters);
    CK(hipFree(d));
    CK(hipFree(dA));
    CK(hipFree(dB));
    CK(hipFree(dC));
    CKB(hipblasDestroy(h));
}

static void sustained_section(int seconds) {
    device_info();
    hipblasHandle_t h;
    CKB(hipblasCreate(&h));
    const int n = 8192;
    std::vector<__half> HA((size_t)n * n, __half(1.0f)), HB((size_t)n * n, __half(1.0f));
    __half *dA, *dB, *dC;
    CK(hipMalloc(&dA, HA.size() * 2));
    CK(hipMalloc(&dB, HB.size() * 2));
    CK(hipMalloc(&dC, HA.size() * 2));
    CK(hipMemcpy(dA, HA.data(), HA.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dB, HB.data(), HB.size() * 2, hipMemcpyHostToDevice));
    const __half alpha = __half(1.0f), beta = __half(0.0f);
    for (int it = 0; it < 20; it++)
        CKB(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
    CK(hipStreamSynchronize(0));
    double t0 = now_s();
    double t_end = t0 + seconds;
    long ops = 0;
    while (now_s() < t_end) {
        CKB(hipblasHgemm(h, HIPBLAS_OP_N, HIPBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n));
        CK(hipStreamSynchronize(0));
        ops++;
    }
    double dt = now_s() - t0;
    double tflops = 2.0 * n * n * n * ops / dt / 1e12;
    printf("sustained gemm_fp16 n=%d: %.2f TFLOPS over %.1f s (%ld ops, %.4f s/op)\n",
           n, tflops, dt, ops, dt / ops);
    CK(hipFree(dA));
    CK(hipFree(dB));
    CK(hipFree(dC));
    CKB(hipblasDestroy(h));
}

int main(int argc, char **argv) {
    const char *section = argc > 1 ? argv[1] : "all";
    if (std::string(section) == "bw") {
        bw_section();
    } else if (std::string(section) == "gemm") {
        gemm_section();
    } else if (std::string(section) == "launch") {
        launch_section();
    } else if (std::string(section) == "sustained") {
        int seconds = argc > 2 ? std::atoi(argv[2]) : 90;
        sustained_section(seconds);
    } else {
        bw_section();
        printf("---\n");
        gemm_section();
        printf("---\n");
        launch_section();
    }
    return 0;
}
