/* Injected before the graph's convolution dispatch by run_yolov8s_p3.py.
 * This observer is called by the graph master and never runs on kernel workers. */
#include <stddef.h>
#include <time.h>
double p3_conv_ms[64];
double p3_wall(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW,&ts);
    return ts.tv_sec*1000.0+ts.tv_nsec/1e6;
}
