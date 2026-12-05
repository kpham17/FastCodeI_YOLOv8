#ifndef YOLOV8S_P4_PMU_H
#define YOLOV8S_P4_PMU_H

#include <stdint.h>

enum { P4_EVENTS = 6, P4_WORKERS = 8, P4_OPS = 64 };
typedef struct {
    uint64_t count, enabled, running, values[P4_EVENTS];
} p4_counts;
typedef struct {
    uint64_t start_ns, end_ns, cpu_ns, enabled, running, events[P4_EVENTS];
    int cpu, first, last, error, rows;
} p4_worker;

extern p4_worker p4_workers[P4_OPS][P4_WORKERS];
extern uint64_t p4_op_start[P4_OPS], p4_op_end[P4_OPS];
extern int p4_op;
uint64_t p4_clock(int clock_id);
p4_counts p4_read(void);
int p4_pmu_error(void);
p4_worker p4_enter(int first, int last, int rows, p4_counts *before);
void p4_leave(p4_worker worker, p4_counts before, int tid);

#endif
