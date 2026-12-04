#define _GNU_SOURCE
#include "conv_layer.h"

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

static double seconds(void)
{
#ifdef _WIN32
    LARGE_INTEGER now, frequency;
    if (!QueryPerformanceCounter(&now) || !QueryPerformanceFrequency(&frequency)) abort();
    return (double)now.QuadPart / frequency.QuadPart;
#else
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) abort();
    return (double)now.tv_sec + now.tv_nsec * 1e-9;
#endif
}

static int compare(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static void check_status(int status)
{
    if (status) {
        fprintf(stderr, "benchmark kernel status %d\n", status);
        exit(2);
    }
}

typedef struct {
    uint64_t cycles, enabled, running;
} cycle_sample;

static int open_cycles(void)
{
#ifdef __linux__
    struct perf_event_attr event = {0};
    event.type = PERF_TYPE_HARDWARE;
    event.size = sizeof(event);
    event.config = PERF_COUNT_HW_CPU_CYCLES;
    event.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    event.exclude_kernel = 1;
    event.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &event, 0, -1, -1, PERF_FLAG_FD_CLOEXEC);
#else
    return -1;
#endif
}

static cycle_sample sample_cycles(int fd)
{
    cycle_sample result = {0};
#ifdef __linux__
    if (fd >= 0 && read(fd, &result, sizeof(result)) != (ssize_t)sizeof(result))
        result = (cycle_sample){0};
#else
    (void)fd;
#endif
    return result;
}

static void measure(conv2d_spec spec, int image_side, int divisor, int views, int cycles_fd)
{
    enum { trials = 7 };
    int side = image_side / divisor;
    conv2d_extent shape;
    check_status(conv2d_output_shape(spec, side, side, &shape));
    double start = seconds();
    size_t prefix = views ? (size_t)side * side * 16 : 0;
    size_t output_prefix = views ? (size_t)shape.height * shape.width * 16 : 0;
    float *src = _mm_malloc((prefix + shape.input_count) * sizeof(float), 64);
    float *dst = _mm_malloc((output_prefix + shape.output_count) * sizeof(float), 64);
    size_t weight_count = (size_t)spec.input_channels * spec.output_channels *
                          spec.kernel_size * spec.kernel_size;
    float *weights = malloc(weight_count * sizeof(float));
    if (!src || !dst || !weights) exit(2);
    for (size_t i = 0; i < shape.input_count; ++i)
        src[prefix + i] = spec.input_channels == 3 && i % 16 >= 3 ?
            0.0f : ((int)(i % 23) - 11) * 0.03125f;
    for (size_t i = 0; i < weight_count; ++i)
        weights[i] = ((int)(i % 11) - 5) * 0.015625f;
    conv_layer layer = {0};
    check_status(conv_layer_prepare(&layer, spec, CONV_SILU, weights, weight_count, NULL, 0, NULL));
    double setup_ms = (seconds() - start) * 1000.0;
    size_t packed_count = conv2d_packed_count(spec);

    double raw[trials], prepared[trials], cycles[trials];
    size_t cycle_count = 0;
    for (int trial = -2; trial < trials; ++trial) {
        cycle_sample before = sample_cycles(cycles_fd);
        start = seconds();
        check_status(conv2d_forward(spec, side, side, src + prefix, shape.input_count,
                                   layer.params, packed_count, dst + output_prefix, shape.output_count));
        double raw_ms = (seconds() - start) * 1000.0;
        cycle_sample after = sample_cycles(cycles_fd);
        start = seconds();
        check_status(conv_layer_forward(&layer, side, side, src + prefix, shape.input_count,
                                        dst + output_prefix, shape.output_count));
        double prepared_ms = (seconds() - start) * 1000.0;
        if (trial >= 0) {
            raw[trial] = raw_ms;
            prepared[trial] = prepared_ms;
            if (before.cycles && after.cycles > before.cycles &&
                after.enabled - before.enabled == after.running - before.running)
                cycles[cycle_count++] = (double)(after.cycles - before.cycles);
        }
    }
    double flops = 2.0 * shape.height * shape.width * spec.input_channels *
                   spec.output_channels * spec.kernel_size * spec.kernel_size;
    qsort(raw, trials, sizeof(raw[0]), compare);
    qsort(prepared, trials, sizeof(prepared[0]), compare);
    printf("%d,%d,%d,%d,%d,%d,%d,%.0f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f",
           image_side, side, shape.width, spec.input_channels, spec.output_channels,
           spec.kernel_size, spec.stride, flops, setup_ms,
           raw[trials / 2], raw[0], raw[trials - 1],
           prepared[trials / 2], prepared[0], prepared[trials - 1]);
    if (cycle_count == trials) {
        qsort(cycles, cycle_count, sizeof(cycles[0]), compare);
        printf(",%.0f,%.5f\n", cycles[trials / 2], flops / cycles[trials / 2]);
    } else {
        puts(",N/A,N/A");
    }
    fflush(stdout);
    conv_layer_destroy(&layer);
    free(weights);
    _mm_free(dst);
    _mm_free(src);
}

int main(int argc, char **argv)
{
    int image_side = argc > 1 ? atoi(argv[1]) : 640;
    int views = argc == 3 && strcmp(argv[2], "--views") == 0;
    if ((image_side != 640 && image_side != 1024 && image_side != 2048) ||
        argc > 3 || (argc == 3 && !views)) {
        fprintf(stderr, "usage: %s [640|1024|2048] [--views]\n", argv[0]);
        return 2;
    }
    const struct { conv2d_spec spec; int divisor; } cases[] = {
        {{3,    32, 3, 2}, 1},
        {{64,   64, 1, 1}, 4},
        {{128, 128, 1, 1}, 8},
        {{64,   64, 3, 1}, 8},
        {{64,  128, 3, 2}, 4},
        {{128, 128, 3, 1}, 16},
        {{1024,512, 1, 1}, 32},
        {{768, 256, 1, 1}, 16}
    };
    puts("image_side,input_side,output_side,cin,cout,k,stride,logical_flops,setup_ms,"
         "raw_median_ms,raw_min_ms,raw_max_ms,prepared_median_ms,prepared_min_ms,prepared_max_ms,"
         "raw_median_core_cycles,logical_flops_per_raw_core_cycle");
    int cycles_fd = open_cycles();
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        measure(cases[i].spec, image_side, cases[i].divisor, views, cycles_fd);
#ifdef __linux__
    if (cycles_fd >= 0) close(cycles_fd);
#endif
    return 0;
}
