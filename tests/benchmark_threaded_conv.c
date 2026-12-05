#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "../include/silu.h"
#include "../include/conv2D_threaded_L1.h"

#define BASE 2.1
#define ACTUAL 1.5

#define SILU_FLOPS 16
#define CONV_FLOPS 2
#define RUNS 10

// timing routine for reading the time stamp counter
static __inline__ unsigned long long rdtsc(void) {
    unsigned hi, lo;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi));
    return ((unsigned long long)lo) | (((unsigned long long)hi) << 32);
}

// HW -> height and width
void test_SILU(int HW, int C) {
    unsigned long long t0, t1, sum;
    float *input, *output;

    const int count = HW * HW * C;
    const long long totalFLOPS = (long long)SILU_FLOPS * count;
    input  = (float *)_mm_malloc((size_t)count * sizeof(float), 64);
    output = (float *)_mm_malloc((size_t)count * sizeof(float), 64);

    for (int i = 0; i != count; ++i) {
        input[i] = ((float)rand()) / ((float)RAND_MAX);
    }

    printf("SILU: \t%d \t %d\t %d\t %lld\t", HW, HW, C, totalFLOPS);

    sum = 0;
    for (int runs = 0; runs != RUNS; ++runs) {
        t0 = rdtsc();
        taylor_SILU(input, HW, HW, C, output);
        t1 = rdtsc();
        sum += (t1 - t0);
    }
    volatile float sink = output[1];
    (void)sink;

    printf(" %lf\t %lf\n", (double)sum / RUNS, ((double)totalFLOPS) / ((double)sum * ACTUAL / BASE / RUNS));

    _mm_free(input);
    _mm_free(output);
}

// HW -> height and width (square YOLO map: (HW * HW) % 6 == 4)
void test_conv_1(int HW, int C, int num_threads) {
    unsigned long long t0, t1, sum;
    float *a, *b, *c;

    size_t input_size  = (size_t)HW * HW * C;
    size_t kernel_size = (size_t)C * C;

    long long totalFLOPS = (long long)CONV_FLOPS * HW * HW * C * C;
    a = (float *)_mm_malloc(input_size * sizeof(float), 64);
    b = (float *)_mm_malloc(kernel_size * sizeof(float), 64);
    c = (float *)_mm_malloc(input_size * sizeof(float), 64);

    for (size_t i = 0; i != input_size; ++i) {
        a[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != kernel_size; ++i) {
        b[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != input_size; ++i) {
        c[i] = 0.0f;
    }

    printf("Conv1: \t%d \t %d\t %d\t  %lld\t", HW, HW, C, totalFLOPS);

    sum = 0;
    for (int runs = 0; runs != RUNS; ++runs) {
        t0 = rdtsc();
        conv_1x1_stride1_chwc_yolov8l_flat_6x32_omp(a, HW, HW, C, b, C, c, num_threads);
        t1 = rdtsc();
        sum += (t1 - t0);
    }
    volatile float sink = c[0];
    (void)sink;

    printf(" %lf\t %lf\n", (double)sum / RUNS, ((double)totalFLOPS) / ((double)sum * ACTUAL / BASE / RUNS));

    _mm_free(a);
    _mm_free(b);
    _mm_free(c);
}

// HW -> height and width
void test_conv_3s1(int HW, int C, int num_threads) {
    unsigned long long t0, t1, sum;
    float *a, *b, *c;

    size_t input_size  = (size_t)HW * HW * C;
    size_t kernel_size = (size_t)9 * C * C;
    size_t output_size = (size_t)HW * HW * C;

    long long totalFLOPS = (long long)CONV_FLOPS * HW * HW * C * C * 9;
    a = (float *)_mm_malloc(input_size * sizeof(float), 64);
    b = (float *)_mm_malloc(kernel_size * sizeof(float), 64);
    c = (float *)_mm_malloc(output_size * sizeof(float), 64);

    for (size_t i = 0; i != input_size; ++i) {
        a[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != kernel_size; ++i) {
        b[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != output_size; ++i) {
        c[i] = 0.0f;
    }

    printf("Conv3s1: \t%d \t %d\t %d\t  %lld\t", HW, HW, C, totalFLOPS);

    sum = 0;
    for (int runs = 0; runs != RUNS; ++runs) {
        t0 = rdtsc();
        conv_3x3(a, HW, HW, C, b, C, 1, c, num_threads);
        t1 = rdtsc();
        sum += (t1 - t0);
    }
    volatile float sink = c[0];
    (void)sink;

    printf(" %lf\t %lf\n", (double)sum / RUNS, ((double)totalFLOPS) / ((double)sum * ACTUAL / BASE / RUNS));

    _mm_free(a);
    _mm_free(b);
    _mm_free(c);
}

// HW -> height and width
void test_conv_3s2(int HW, int C, int num_threads) {
    unsigned long long t0, t1, sum;
    float *a, *b, *c;

    const int out_HW = (HW - 1) / 2 + 1;
    size_t input_size  = (size_t)HW * HW * C;
    size_t kernel_size = (size_t)9 * C * C;
    size_t output_size = (size_t)out_HW * out_HW * C;

    long long totalFLOPS = (long long)CONV_FLOPS * out_HW * out_HW * C * C * 9;
    a = (float *)_mm_malloc(input_size * sizeof(float), 64);
    b = (float *)_mm_malloc(kernel_size * sizeof(float), 64);
    c = (float *)_mm_malloc(output_size * sizeof(float), 64);

    for (size_t i = 0; i != input_size; ++i) {
        a[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != kernel_size; ++i) {
        b[i] = ((float)rand()) / ((float)RAND_MAX);
    }
    for (size_t i = 0; i != output_size; ++i) {
        c[i] = 0.0f;
    }

    printf("Conv3s2: \t%d \t %d\t %d\t  %lld\t", HW, HW, C, totalFLOPS);

    sum = 0;
    for (int runs = 0; runs != RUNS; ++runs) {
        t0 = rdtsc();
        conv_3x3(a, HW, HW, C, b, C, 2, c, num_threads);
        t1 = rdtsc();
        sum += (t1 - t0);
    }
    volatile float sink = c[0];
    (void)sink;

    printf(" %lf\t %lf\n", (double)sum / RUNS, ((double)totalFLOPS) / ((double)sum * ACTUAL / BASE / RUNS));

    _mm_free(a);
    _mm_free(b);
    _mm_free(c);
}

int main(int argc, char **argv) {
    int num_threads = (argc > 1) ? atoi(argv[1]) : 0; // 0 = default OMP_NUM_THREADS / max threads

    // SILU
    test_SILU(40, 64);
    test_SILU(40, 128);
    test_SILU(40, 512);

    // Convolutions
    test_conv_1(40, 512, num_threads);
    test_conv_3s1(80, 128, num_threads);
    test_conv_3s2(80, 256, num_threads);
    return 0;
}