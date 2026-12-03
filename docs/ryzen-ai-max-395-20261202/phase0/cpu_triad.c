/* CPU-side unified-memory (LPDDR5X) triad bandwidth, STREAM method.
 * C[i] = A[i] + scalar*B[i]; reports best-of-passes GB/s.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define N 200000000L /* 2e8 floats = 800 MB per array, 2.4 GB total */

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(void) {
    const int passes = 20;
    float *a = malloc(N * sizeof(float));
    float *b = malloc(N * sizeof(float));
    float *c = malloc(N * sizeof(float));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
    for (long i = 0; i < N; i++) { a[i] = 1.0f; b[i] = 2.0f; c[i] = 0.0f; }
    const float scalar = 3.0f;
    double best = 0.0;
    for (int p = 0; p < passes; p++) {
        double t0 = now_sec();
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (long i = 0; i < N; i++) c[i] = a[i] + scalar * b[i];
        double t1 = now_sec();
        double gbs = 3.0 * (double)N * 4.0 / (t1 - t0) / 1e9;
        if (gbs > best) best = gbs;
#ifdef _OPENMP
#pragma omp parallel for
#endif
        for (long i = 0; i < N; i++) c[i] = 0.0f;
    }
    long threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif
    printf("triad_best GB/s: %.2f (threads=%ld, N=%ld, passes=%d)\n", best, threads, N, passes);
    return 0;
}
