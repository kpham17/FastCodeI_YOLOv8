#define _GNU_SOURCE
#include "yolov8s_p4_pmu.h"
#include <errno.h>
#include <linux/perf_event.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

_Alignas(64) p4_worker p4_workers[P4_OPS][P4_WORKERS];
uint64_t p4_op_start[P4_OPS], p4_op_end[P4_OPS];
int p4_op;
static _Thread_local int fds[P4_EVENTS], initialized, failed, count;

uint64_t p4_clock(int clock_id) {
    struct timespec t;
    if (clock_gettime(clock_id, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void init(void) {
    const char *group = getenv("Y8_PMU_SET");
    // Cascade Lake model 85. Raw event encodings come from perf list --details.
    const uint64_t core[] = {0x80c7, 0x040004a3ULL, 0x140014a3ULL};
    const uint64_t cache[] = {0x08d1, 0x10d1, 0x20d1};
    const uint64_t issue[] = {0x01a1, 0x04a1, 0x08a1};
    const uint64_t extra[] = {0x019c, 0x1ff1, 0x10a1};
    const uint64_t basic[] = {PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_REF_CPU_CYCLES,
                              PERF_COUNT_HW_INSTRUCTIONS};
    const uint64_t *raw = !group || !strcmp(group, "core") ? core
                        : !strcmp(group, "cache") ? cache
                        : !strcmp(group, "issue") ? issue
                        : !strcmp(group, "extra") ? extra : NULL;
    count = raw ? P4_EVENTS : 3;
    for (int i = 0; i < count; ++i) {
        struct perf_event_attr attr = {
            .size = sizeof(attr), .type = i < 3 ? PERF_TYPE_HARDWARE : PERF_TYPE_RAW,
            .config = i < 3 ? basic[i] : raw[i - 3], .exclude_kernel = 1,
            .exclude_hv = 1, .read_format = PERF_FORMAT_GROUP |
                   PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING,
        };
        fds[i] = syscall(SYS_perf_event_open, &attr, 0, -1, i ? fds[0] : -1, 0);
        if (fds[i] < 0) {
            failed = errno;
            for (int j = 0; j < i; ++j) close(fds[j]);
            break;
        }
    }
    initialized = 1;
}

p4_counts p4_read(void) {
    if (!initialized) init();
    p4_counts c = {0};
    if (!failed) {
        const ssize_t expected = (3 + count) * sizeof(uint64_t);
        const ssize_t n = read(fds[0], &c, sizeof(c));
        if (n != expected || c.count != (uint64_t)count) {
            failed = n < 0 ? errno : EIO;
            return (p4_counts){0};
        }
    }
    return c;
}

int p4_pmu_error(void) { return failed; }

p4_worker p4_enter(int first, int last, int rows, p4_counts *before) {
    p4_worker w = {0};
    w.cpu = sched_getcpu();
    w.first = first;
    w.last = last;
    w.rows = rows;
    *before = p4_read();
    w.cpu_ns = p4_clock(CLOCK_THREAD_CPUTIME_ID);
    w.start_ns = p4_clock(CLOCK_MONOTONIC_RAW);
    return w;
}

void p4_leave(p4_worker worker, p4_counts before, int tid) {
    worker.end_ns = p4_clock(CLOCK_MONOTONIC_RAW);
    worker.cpu_ns = p4_clock(CLOCK_THREAD_CPUTIME_ID) - worker.cpu_ns;
    const p4_counts after = p4_read();
    worker.error = failed;
    worker.enabled = after.enabled - before.enabled;
    worker.running = after.running - before.running;
    for (int i = 0; i < (int)after.count; ++i)
        worker.events[i] = after.values[i] - before.values[i];
    p4_workers[p4_op][tid] = worker;
}
