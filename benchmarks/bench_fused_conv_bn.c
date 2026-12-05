#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "../include/fused_conv2d_bn_threaded_L1.h"

enum { H = 80, W = 80, INPUT_C = 128, OUTPUT_C = 128, WARMUPS = 2 };
enum {
    SINGLE_FMA_PEAK_FLOPS_PER_CORE_CYCLE = 32,
    DUAL_FMA_PEAK_FLOPS_PER_CORE_CYCLE = 64
};

static volatile float sink;

typedef struct {
    int *fds;
    size_t count;
} CycleCounters;

static int open_perf_counter(pid_t tid)
{
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_CPU_CYCLES;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    return (int)syscall(__NR_perf_event_open, &attr, tid, -1, -1, 0);
}

static CycleCounters open_cycle_counters(void)
{
    CycleCounters counters = {NULL, 0};
    DIR *tasks = opendir("/proc/self/task");
    if (!tasks)
        return counters;

    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(tasks)) != NULL) {
        char *end = NULL;
        errno = 0;
        const long tid = strtol(entry->d_name, &end, 10);
        if (errno || end == entry->d_name || *end != '\0' || tid <= 0)
            continue;
        if (counters.count == capacity) {
            const size_t new_capacity = capacity ? capacity * 2 : 8;
            int *new_fds = realloc(counters.fds, new_capacity * sizeof(int));
            if (!new_fds)
                goto unavailable;
            counters.fds = new_fds;
            capacity = new_capacity;
        }
        const int fd = open_perf_counter((pid_t)tid);
        if (fd < 0)
            goto unavailable;
        counters.fds[counters.count++] = fd;
    }
    closedir(tasks);
    if (counters.count == 0)
        goto unavailable_closed;
    return counters;

unavailable:
    closedir(tasks);
unavailable_closed:
    for (size_t i = 0; i < counters.count; ++i)
        close(counters.fds[i]);
    free(counters.fds);
    counters.fds = NULL;
    counters.count = 0;
    return counters;
}

static int control_cycle_counters(const CycleCounters counters,
                                  unsigned long request)
{
    for (size_t i = 0; i < counters.count; ++i) {
        if (ioctl(counters.fds[i], request, 0) != 0)
            return 0;
    }
    return 1;
}

static int read_cycle_counters(const CycleCounters counters, uint64_t *total)
{
    *total = 0;
    for (size_t i = 0; i < counters.count; ++i) {
        uint64_t value;
        if (read(counters.fds[i], &value, sizeof(value)) != sizeof(value))
            return 0;
        *total += value;
    }
    return 1;
}

static void close_cycle_counters(CycleCounters counters)
{
    for (size_t i = 0; i < counters.count; ++i)
        close(counters.fds[i]);
    free(counters.fds);
}

static double now_seconds(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &time) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)time.tv_sec + (double)time.tv_nsec * 1e-9;
}

static int compare_double(const void *left, const void *right)
{
    const double a = *(const double *)left;
    const double b = *(const double *)right;
    return (a > b) - (a < b);
}

static float sample(size_t index, int modulus, float scale)
{
    return ((float)(index * 37u % (size_t)modulus) - (float)(modulus / 2)) * scale;
}

static void pack_kernel(float *packed, int kernel_size)
{
    const int input_blocks = INPUT_C / 16;
    const int output_pairs = OUTPUT_C / 32;
    size_t dst = 0;
    for (int obp = 0; obp < output_pairs; ++obp) {
        for (int ib = 0; ib < input_blocks; ++ib) {
            for (int ky = 0; ky < kernel_size; ++ky) {
                for (int kx = 0; kx < kernel_size; ++kx) {
                    for (int ic = 0; ic < 16; ++ic) {
                        const int global_ic = ib * 16 + ic;
                        for (int oc = 0; oc < 32; ++oc) {
                            const int global_oc = obp * 32 + oc;
                            const size_t index =
                                (((size_t)ky * kernel_size + kx) * INPUT_C +
                                 global_ic) * OUTPUT_C + global_oc;
                            packed[dst++] = sample(index, 101, 0.0007f);
                        }
                    }
                }
            }
        }
    }
}

static void fill_inputs(float *input, float *scale, float *shift)
{
    const size_t input_count = (size_t)H * W * INPUT_C;
    for (size_t i = 0; i < input_count; ++i)
        input[i] = sample(i, 97, 0.004f);
    for (int oc = 0; oc < OUTPUT_C; ++oc) {
        scale[oc] = 0.75f + (float)(oc % 17) * 0.01f;
        shift[oc] = (float)(oc % 13 - 6) * 0.003f;
    }
}

static size_t output_index(int y, int x, int oc)
{
    const int plane = H * W;
    return (size_t)(oc / 16) * plane * 16 +
           ((size_t)y * W + x) * 16 + (size_t)(oc % 16);
}

static float reference_value(const float *input, const float *packed,
                             const float *scale, const float *shift,
                             int kernel_size, int y, int x, int oc)
{
    float sum = 0.0f;
    const int input_blocks = INPUT_C / 16;
    for (int ky = 0; ky < kernel_size; ++ky) {
        for (int kx = 0; kx < kernel_size; ++kx) {
            const int iy = y + ky - (kernel_size / 2);
            const int ix = x + kx - (kernel_size / 2);
            if (iy < 0 || iy >= H || ix < 0 || ix >= W)
                continue;
            for (int ic = 0; ic < INPUT_C; ++ic) {
                const int obp = oc / 32;
                const int ib = ic / 16;
                const int ic_in_block = ic % 16;
                const int oc_in_pair = oc % 32;
                const size_t packed_index =
                    (size_t)obp * input_blocks * kernel_size * kernel_size * 16 * 32 +
                    (size_t)ib * kernel_size * kernel_size * 16 * 32 +
                    ((size_t)ky * kernel_size + kx) * 16 * 32 +
                    (size_t)ic_in_block * 32 + oc_in_pair;
                const size_t input_index =
                    (size_t)(ic / 16) * H * W * 16 +
                    ((size_t)iy * W + ix) * 16 + (size_t)(ic % 16);
                sum += input[input_index] * packed[packed_index];
            }
        }
    }
    return sum * scale[oc] + shift[oc];
}

static int check_selected_outputs(const float *input, const float *packed,
                                 const float *scale, const float *shift,
                                 const float *output, int kernel_size)
{
    const int points[][2] = {{0, 0}, {H / 2, W / 2}, {H - 1, W - 1}};
    for (size_t p = 0; p < sizeof(points) / sizeof(points[0]); ++p) {
        for (int oc = 0; oc < OUTPUT_C; ++oc) {
            const int y = points[p][0], x = points[p][1];
            const float expected = reference_value(
                input, packed, scale, shift, kernel_size, y, x, oc);
            const float actual = output[output_index(y, x, oc)];
            if (!isfinite(actual) ||
                fabsf(actual - expected) > 2e-5f * (1.0f + fabsf(expected))) {
                fprintf(stderr,
                        "output check failed: kernel=%dx%d y=%d x=%d oc=%d "
                        "expected=%.9g actual=%.9g\n",
                        kernel_size, kernel_size, y, x, oc, expected, actual);
                return 0;
            }
        }
    }
    return 1;
}

static void run_kernel(int kernel_size, const float *input, const float *packed,
                       const float *scale, const float *shift, float *output,
                       int num_threads)
{
    if (kernel_size == 1) {
        conv_1x1_bn_stride1_chwc_yolov8l_flat_6x32_omp(
            input, H, W, INPUT_C, packed, scale, shift, OUTPUT_C, output,
            num_threads);
    } else {
        conv_3x3_bn(input, H, W, INPUT_C, packed, scale, shift, OUTPUT_C, 1,
                    output, num_threads);
    }
}

static int benchmark(int kernel_size, int num_threads, int repeats)
{
    const size_t input_count = (size_t)H * W * INPUT_C;
    const size_t output_count = (size_t)H * W * OUTPUT_C;
    const size_t packed_count =
        (size_t)(OUTPUT_C / 32) * (INPUT_C / 16) *
        kernel_size * kernel_size * 16 * 32;
    float *input = _mm_malloc(input_count * sizeof(float), 64);
    float *packed = _mm_malloc(packed_count * sizeof(float), 64);
    float *output = _mm_malloc(output_count * sizeof(float), 64);
    float *scale = _mm_malloc(OUTPUT_C * sizeof(float), 64);
    float *shift = _mm_malloc(OUTPUT_C * sizeof(float), 64);
    double *samples = malloc((size_t)repeats * sizeof(double));
    if (!input || !packed || !output || !scale || !shift || !samples) {
        fprintf(stderr, "benchmark allocation failed\n");
        free(samples);
        _mm_free(input);
        _mm_free(packed);
        _mm_free(output);
        _mm_free(scale);
        _mm_free(shift);
        return 0;
    }

    pack_kernel(packed, kernel_size);
    fill_inputs(input, scale, shift);
    for (int i = 0; i < WARMUPS; ++i)
        run_kernel(kernel_size, input, packed, scale, shift, output, num_threads);
    if (!check_selected_outputs(input, packed, scale, shift, output, kernel_size)) {
        free(samples);
        _mm_free(input);
        _mm_free(packed);
        _mm_free(output);
        _mm_free(scale);
        _mm_free(shift);
        return 0;
    }

    CycleCounters counters = open_cycle_counters();
    const int have_cycles = counters.count > 0;
    if (!have_cycles)
        fprintf(stderr, "core-cycle counters unavailable; reporting wall time only\n");
    if (have_cycles &&
        (!control_cycle_counters(counters, PERF_EVENT_IOC_RESET) ||
         !control_cycle_counters(counters, PERF_EVENT_IOC_ENABLE))) {
        fprintf(stderr, "could not start all core-cycle counters\n");
        close_cycle_counters(counters);
        counters.count = 0;
    }

    for (int i = 0; i < repeats; ++i) {
        const double start = now_seconds();
        run_kernel(kernel_size, input, packed, scale, shift, output, num_threads);
        samples[i] = now_seconds() - start;
        sink = output[output_count / 2];
    }
    uint64_t total_cycles = 0;
    if (counters.count > 0) {
        if (!control_cycle_counters(counters, PERF_EVENT_IOC_DISABLE) ||
            !read_cycle_counters(counters, &total_cycles)) {
            fprintf(stderr, "could not read all core-cycle counters\n");
            total_cycles = 0;
        }
        close_cycle_counters(counters);
    }
    qsort(samples, (size_t)repeats, sizeof(double), compare_double);

    const int output_h = H;
    const int output_w = W;
    const double valid_kernel_terms = kernel_size == 1
        ? (double)output_h * output_w * INPUT_C * OUTPUT_C
        : (double)(3 * H - 2) * (3 * W - 2) * INPUT_C * OUTPUT_C;
    const double batchnorm_terms = (double)output_h * output_w * OUTPUT_C;
    const double flops = 2.0 * (valid_kernel_terms + batchnorm_terms);
    const double median = samples[repeats / 2];
    const double flops_per_cycle = total_cycles
        ? flops * repeats / (double)total_cycles : -1.0;
    const double single_fma_utilization =
        flops_per_cycle / SINGLE_FMA_PEAK_FLOPS_PER_CORE_CYCLE * 100.0;
    const double dual_fma_utilization =
        flops_per_cycle / DUAL_FMA_PEAK_FLOPS_PER_CORE_CYCLE * 100.0;
    printf("%dx%d,%d,%d,%d,%d,%d,%d,%zu,%.0f,%.3f,%.3f,%.0f,%.3f,%.2f,%.2f\n",
           kernel_size, kernel_size, H, W, INPUT_C, OUTPUT_C, num_threads,
           repeats, counters.count, flops, median * 1e6, flops / median / 1e9,
           total_cycles ? (double)total_cycles / repeats : -1.0,
           flops_per_cycle,
           total_cycles ? single_fma_utilization : -1.0,
           total_cycles ? dual_fma_utilization : -1.0);

    free(samples);
    _mm_free(input);
    _mm_free(packed);
    _mm_free(output);
    _mm_free(scale);
    _mm_free(shift);
    return 1;
}

int main(int argc, char **argv)
{
    const int num_threads = argc > 1 ? atoi(argv[1]) : 1;
    const int repeats = argc > 2 ? atoi(argv[2]) : 9;
    const char *kernel = argc > 3 ? argv[3] : "both";
    if (num_threads < 1 || repeats < 3 || repeats % 2 == 0 ||
        (strcmp(kernel, "1x1") && strcmp(kernel, "3x3") &&
         strcmp(kernel, "both"))) {
        fprintf(stderr, "usage: %s [threads>=1] [odd-repeats>=3] [1x1|3x3|both]\n",
                argv[0]);
        return EXIT_FAILURE;
    }

    puts("kernel,H,W,Cin,Cout,threads,repeats,counter_threads,flops_per_call,"
         "median_us,GFLOP_per_s,core_cycles_per_call,flops_per_core_cycle,"
         "util_32_flops_core_cycle_pct,util_64_flops_core_cycle_pct");
    if ((!strcmp(kernel, "1x1") || !strcmp(kernel, "both")) &&
        !benchmark(1, num_threads, repeats))
        return EXIT_FAILURE;
    if ((!strcmp(kernel, "3x3") || !strcmp(kernel, "both")) &&
        !benchmark(3, num_threads, repeats))
        return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
