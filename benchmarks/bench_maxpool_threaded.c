#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "../include/maxpool.h"

enum {
    H = 14,
    W = 16,
    CHANNELS = 16,
    TILE_OUTPUTS = 25,
    TILE_INPUTS_PER_OUTPUT = 25,
    COMPARISONS_PER_LANE = TILE_INPUTS_PER_OUTPUT - 1,
    COMPARISON_EQUIVALENTS_PER_TILE =
        TILE_OUTPUTS * CHANNELS * COMPARISONS_PER_LANE,
    MAX_THREADS = 256,
    SAMPLES = 7,
    WARMUP_REPEATS = 100,
    PEAK_COMPARISONS_PER_CORE_CYCLE = 16
};

static volatile float sink;

typedef struct {
    int *fds;
    size_t count;
} CycleCounters;

static int parse_positive(const char *text, int maximum, int *result)
{
    char *end = NULL;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || end == text || *end != '\0' || value < 1 || value > maximum)
        return 0;
    *result = (int)value;
    return 1;
}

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
    if (!tasks) return counters;

    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(tasks)) != NULL) {
        char *end = NULL;
        errno = 0;
        long tid = strtol(entry->d_name, &end, 10);
        if (errno || end == entry->d_name || *end != '\0' || tid <= 0)
            continue;
        if (counters.count == capacity) {
            size_t new_capacity = capacity ? capacity * 2 : 8;
            int *new_fds = realloc(counters.fds, new_capacity * sizeof(int));
            if (!new_fds) goto unavailable;
            counters.fds = new_fds;
            capacity = new_capacity;
        }
        int fd = open_perf_counter((pid_t)tid);
        if (fd < 0) goto unavailable;
        counters.fds[counters.count++] = fd;
    }
    closedir(tasks);
    if (counters.count > 0) return counters;
    goto unavailable_closed;

unavailable:
    closedir(tasks);
unavailable_closed:
    for (size_t i = 0; i < counters.count; ++i) close(counters.fds[i]);
    free(counters.fds);
    counters.fds = NULL;
    counters.count = 0;
    return counters;
}

static int control_counters(CycleCounters counters, unsigned long request)
{
    for (size_t i = 0; i < counters.count; ++i) {
        if (ioctl(counters.fds[i], request, 0) != 0) return 0;
    }
    return 1;
}

static int read_counters(CycleCounters counters, uint64_t *total)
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

static void close_counters(CycleCounters counters)
{
    for (size_t i = 0; i < counters.count; ++i) close(counters.fds[i]);
    free(counters.fds);
}

static uint64_t now_ns(void)
{
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &time) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (uint64_t)time.tv_sec * 1000000000ull + (uint64_t)time.tv_nsec;
}

static int compare_u64(const void *left, const void *right)
{
    uint64_t a = *(const uint64_t *)left;
    uint64_t b = *(const uint64_t *)right;
    return (a > b) - (a < b);
}

static float *allocate_floats(size_t count)
{
    float *result = NULL;
    int status = posix_memalign((void **)&result, 64, count * sizeof(float));
    if (status != 0) {
        fprintf(stderr, "posix_memalign: %s\n", strerror(status));
        exit(EXIT_FAILURE);
    }
    return result;
}

static void run_tile(const float *input, float *output)
{
    const size_t center = ((size_t)2 * W + 2) * 16;
    maxpool_tile_5x5_chw16_avx512(
        input + center, output + center, W * 16, W * 16);
}

static void run_team(const float *inputs, float *outputs, float *thread_sinks,
                     int threads, int repeats, int *actual_threads)
{
    const size_t tensor_count = (size_t)H * W * 16;
#pragma omp parallel num_threads(threads)
    {
        const int tid = omp_get_thread_num();
        if (actual_threads) {
#pragma omp single
            *actual_threads = omp_get_num_threads();
        }
        const float *input = inputs + (size_t)tid * tensor_count;
        float *output = outputs + (size_t)tid * tensor_count;
        for (int i = 0; i < repeats; ++i) run_tile(input, output);
        thread_sinks[tid] = output[((size_t)2 * W + 2) * 16];
    }
    for (int tid = 0; tid < threads; ++tid) sink += thread_sinks[tid];
}

static int check_tile(const float *input, const float *output)
{
    const size_t center = ((size_t)2 * W + 2) * 16;
    for (int oh = 0; oh < 5; ++oh) {
        for (int ow = 0; ow < 5; ++ow) {
            for (int c = 0; c < CHANNELS; ++c) {
                float expected = -INFINITY;
                for (int kh = 0; kh < 5; ++kh) {
                    for (int kw = 0; kw < 5; ++kw) {
                        size_t index =
                            ((size_t)(2 + oh + kh) * W + 2 + ow + kw) * 16 + c;
                        if (input[index] > expected) expected = input[index];
                    }
                }
                size_t output_index =
                    center + ((size_t)oh * W + ow) * 16 + c;
                if (!isfinite(output[output_index]) ||
                    output[output_index] != expected) {
                    fprintf(stderr,
                            "maxpool check failed at (%d,%d,%d): "
                            "expected %.9g, got %.9g\n",
                            oh, ow, c, expected, output[output_index]);
                    return 0;
                }
            }
        }
    }
    return 1;
}

int main(int argc, char **argv)
{
    int threads = 1;
    int repeats = 10000;
    if ((argc > 1 && !parse_positive(argv[1], MAX_THREADS, &threads)) ||
        (argc > 2 && !parse_positive(argv[2], 1000000, &repeats)) ||
        argc > 3) {
        fprintf(stderr, "usage: %s [threads:1..%d] [repeats_per_thread]\n",
                argv[0], MAX_THREADS);
        return EXIT_FAILURE;
    }
    omp_set_dynamic(0);

    const size_t tensor_count = (size_t)H * W * 16;
    const size_t total_count = tensor_count * (size_t)threads;
    float *inputs = allocate_floats(total_count);
    float *outputs = allocate_floats(total_count);
    float *thread_sinks = calloc((size_t)threads, sizeof(float));
    uint64_t *elapsed = calloc(SAMPLES, sizeof(uint64_t));
    if (!thread_sinks || !elapsed) {
        fprintf(stderr, "benchmark allocation failed\n");
        free(thread_sinks);
        free(elapsed);
        free(inputs);
        free(outputs);
        return EXIT_FAILURE;
    }

    for (int tid = 0; tid < threads; ++tid) {
        size_t base = (size_t)tid * tensor_count;
        for (size_t i = 0; i < tensor_count; ++i)
            inputs[base + i] = (float)((i * 13 + (size_t)tid * 7) % 97) * 0.01f;
        memset(outputs + base, 0, tensor_count * sizeof(float));
    }

    int actual_threads = 0;
    run_team(inputs, outputs, thread_sinks, threads, WARMUP_REPEATS,
             &actual_threads);
    if (actual_threads != threads) {
        fprintf(stderr, "OpenMP created %d of %d requested threads\n",
                actual_threads, threads);
        free(thread_sinks);
        free(elapsed);
        free(inputs);
        free(outputs);
        return EXIT_FAILURE;
    }
    if (!check_tile(inputs, outputs)) {
        free(thread_sinks);
        free(elapsed);
        free(inputs);
        free(outputs);
        return EXIT_FAILURE;
    }

    CycleCounters counters = open_cycle_counters();
    int have_cycles = counters.count == (size_t)threads;
    if (!have_cycles)
        fprintf(stderr,
                "core-cycle counters unavailable for all workers; "
                "reporting wall time only\n");
    uint64_t total_cycles = 0;
    double elapsed_total = 0.0;
    for (int sample = 0; sample < SAMPLES; ++sample) {
        if (have_cycles &&
            (!control_counters(counters, PERF_EVENT_IOC_RESET) ||
             !control_counters(counters, PERF_EVENT_IOC_ENABLE))) {
            fprintf(stderr, "could not start all core-cycle counters\n");
            control_counters(counters, PERF_EVENT_IOC_DISABLE);
            have_cycles = 0;
        }
        uint64_t start = now_ns();
        run_team(inputs, outputs, thread_sinks, threads, repeats, NULL);
        elapsed[sample] = now_ns() - start;
        elapsed_total += (double)elapsed[sample];
        if (have_cycles) {
            uint64_t sample_cycles = 0;
            if (!control_counters(counters, PERF_EVENT_IOC_DISABLE) ||
                !read_counters(counters, &sample_cycles)) {
                fprintf(stderr, "could not read all core-cycle counters\n");
                have_cycles = 0;
            } else {
                total_cycles += sample_cycles;
            }
        }
    }
    close_counters(counters);
    qsort(elapsed, SAMPLES, sizeof(uint64_t), compare_u64);

    const double comparisons =
        (double)COMPARISON_EQUIVALENTS_PER_TILE * threads * repeats * SAMPLES;
    const double comparisons_per_core_cycle = have_cycles
        ? comparisons / (double)total_cycles : -1.0;
    const double utilization = have_cycles
        ? comparisons_per_core_cycle / PEAK_COMPARISONS_PER_CORE_CYCLE * 100.0
        : -1.0;
    const double aggregate_gcomparisons_per_second =
        comparisons / (elapsed_total * 1e-9) / 1e9;

    puts("kernel,threads,repeats_per_thread,samples,counter_threads,"
         "comparison_equiv_per_tile,median_us_per_iteration,"
         "aggregate_Gcomparison_equiv_per_s,comparison_equiv_per_core_cycle,"
         "peak_utilization_pct");
    printf("maxpool_5x5_tile,%d,%d,%d,%zu,%d,%.3f,%.3f,",
           threads, repeats, SAMPLES, have_cycles ? counters.count : 0,
           COMPARISON_EQUIVALENTS_PER_TILE,
           (double)elapsed[SAMPLES / 2] / repeats / 1000.0,
           aggregate_gcomparisons_per_second);
    if (have_cycles)
        printf("%.3f,%.2f\n", comparisons_per_core_cycle, utilization);
    else
        puts("NA,NA");

    free(thread_sinks);
    free(elapsed);
    free(inputs);
    free(outputs);
    return EXIT_SUCCESS;
}
