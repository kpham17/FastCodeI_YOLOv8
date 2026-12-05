#define _POSIX_C_SOURCE 200809L
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include <unistd.h>

#include "conv_layer.h"
#include "fused_upconcat.h"
#include "maxpool.h"
#include "residual_add.h"
#include "silu.h"
#include "universal_concat.h"
#include "yolov8s.h"

enum kind { LAYER, CONV, SILU, POOL, ADD, CONCAT, UPCONCAT, FORWARD };
enum { METRICS = 4, HEADER = 3 };

typedef struct {
    uint64_t time, enabled, running, metric[METRICS];
    unsigned errors;
} stamp;

typedef struct {
    int kind, layer, cin, cout, kernel, stride, side;
    uint64_t ns, bytes, enabled, running, metric[METRICS];
    unsigned errors;
} event;

/* The harness profiles one workspace from one caller at a time. The kernel's
 * worker threads do not execute these wrappers. */
static _Thread_local struct {
    event *events;
    size_t capacity, count;
    const int *fds;
    size_t fd_count;
    int layer;
    uint64_t stage_start;
    event silu;
} run;

static uint64_t clock_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

static stamp sample(int counters)
{
    stamp s = {.time = clock_ns()};
    if (!counters)
        return s;
    for (size_t i = 0; i < run.fd_count; ++i) {
        uint64_t values[HEADER + METRICS];
        if (read(run.fds[i], values, sizeof(values)) != sizeof(values) || values[0] != METRICS) {
            ++s.errors;
            continue;
        }
        s.enabled += values[1];
        s.running += values[2];
        for (size_t j = 0; j < METRICS; ++j)
            s.metric[j] += values[HEADER + j];
    }
    return s;
}

static event elapsed(int kind, stamp begin, stamp end)
{
    event result = {.kind = kind, .layer = run.layer, .ns = end.time - begin.time,
                    .enabled = end.enabled - begin.enabled, .running = end.running - begin.running,
                    .errors = begin.errors + end.errors};
    for (size_t j = 0; j < METRICS; ++j)
        result.metric[j] = end.metric[j] - begin.metric[j];
    return result;
}

static void record(event result)
{
    if (run.count < run.capacity)
        run.events[run.count] = result;
    ++run.count;
}

static void trace(void *context, int layer, yolov8s_feature feature)
{
    (void)context;
    (void)feature;
    if (layer == 10 || layer == 13)
        return;
    const uint64_t now = clock_ns();
    record((event){.kind = LAYER, .layer = layer, .ns = now - run.stage_start});
    run.layer = layer + 1;
    run.stage_start = now;
}

int e2e_profile(const yolov8s_model *model, yolov8s_workspace *workspace,
                yolov8s_feature features[3], event *events, size_t capacity,
                const int *fds, size_t fd_count)
{
    run.events = events;
    run.capacity = capacity;
    run.count = 0;
    run.layer = 0;
    run.fds = fds;
    run.fd_count = fd_count;
    const stamp start = sample(1);
    run.stage_start = clock_ns();
    const int status = yolov8s_forward(model, workspace, features, trace, NULL);
    record(elapsed(FORWARD, start, sample(1)));
    run.events = NULL;
    return status || run.count > capacity ? -1 : (int)run.count;
}

int __real_conv_layer_forward(const conv_layer *, int, int, const float *, size_t, float *, size_t);
int __wrap_conv_layer_forward(const conv_layer *layer, int h, int w,
                              const float *input, size_t input_count, float *output, size_t output_count)
{
    if (!run.events)
        return __real_conv_layer_forward(layer, h, w, input, input_count, output, output_count);
    run.silu = (event){0};
    const stamp start = sample(1);
    const int rc = __real_conv_layer_forward(layer, h, w, input, input_count, output, output_count);
    event result = elapsed(CONV, start, sample(1));
    result.cin = layer->spec.input_channels;
    result.cout = layer->spec.output_channels;
    result.kernel = layer->spec.kernel_size;
    result.stride = layer->spec.stride;
    result.side = h;
    result.ns -= run.silu.ns;
    result.enabled -= run.silu.enabled;
    result.running -= run.silu.running;
    result.errors += run.silu.errors;
    for (size_t j = 0; j < METRICS; ++j)
        result.metric[j] -= run.silu.metric[j];
    record(result);
    return rc;
}

void __real_silu_f32(const float *, float *, size_t);
void __wrap_silu_f32(const float *input, float *output, size_t n)
{
    if (!run.events) {
        __real_silu_f32(input, output, n);
        return;
    }
    const stamp start = sample(1);
    __real_silu_f32(input, output, n);
    run.silu = elapsed(SILU, start, sample(1));
    run.silu.bytes = 2 * n * sizeof(float);
    record(run.silu);
}

int __real_fast_maxpool2d(const float *, float *, int, int, int, int, int, int, int, int, int, int);
int __wrap_fast_maxpool2d(const float *input, float *out, int n, int h, int w, int c,
                          int kh, int kw, int sh, int sw, int ph, int pw)
{
    if (!run.events)
        return __real_fast_maxpool2d(input, out, n, h, w, c, kh, kw, sh, sw, ph, pw);
    const stamp start = sample(0);
    const int rc = __real_fast_maxpool2d(input, out, n, h, w, c, kh, kw, sh, sw, ph, pw);
    event result = elapsed(POOL, start, sample(0));
    result.bytes = 2 * (uint64_t)n * h * w * c * sizeof(float);
    record(result);
    return rc;
}

int __real_residual_add(float *, size_t, const float *, size_t, const float *, size_t, size_t, size_t, size_t);
int __wrap_residual_add(float *out, size_t on, const float *a, size_t an, const float *b, size_t bn,
                         size_t h, size_t w, size_t c)
{
    if (!run.events)
        return __real_residual_add(out, on, a, an, b, bn, h, w, c);
    const stamp start = sample(0);
    const int rc = __real_residual_add(out, on, a, an, b, bn, h, w, c);
    event result = elapsed(ADD, start, sample(0));
    result.bytes = 3 * h * w * c * sizeof(float);
    record(result);
    return rc;
}

int __real_universal_concat_f32(const universal_concat_view *, size_t, float *, size_t, size_t, size_t, size_t);
int __wrap_universal_concat_f32(const universal_concat_view *inputs, size_t count, float *out,
                                 size_t capacity, size_t n, size_t h, size_t w)
{
    if (!run.events)
        return __real_universal_concat_f32(inputs, count, out, capacity, n, h, w);
    const stamp start = sample(0);
    const int rc = __real_universal_concat_f32(inputs, count, out, capacity, n, h, w);
    event result = elapsed(CONCAT, start, sample(0));
    for (size_t i = 0; i < count; ++i)
        result.bytes += 2 * n * h * w * inputs[i].channels * sizeof(float);
    record(result);
    return rc;
}

int __real_fused_upconcat_f32(const float *, size_t, const float *, size_t, float *, size_t,
                             size_t, size_t, size_t, size_t);
int __wrap_fused_upconcat_f32(const float *up, size_t un, const float *skip, size_t sn,
                              float *out, size_t on, size_t h, size_t w, size_t cu, size_t cs)
{
    if (!run.events)
        return __real_fused_upconcat_f32(up, un, skip, sn, out, on, h, w, cu, cs);
    const stamp start = sample(0);
    const int rc = __real_fused_upconcat_f32(up, un, skip, sn, out, on, h, w, cu, cs);
    event result = elapsed(UPCONCAT, start, sample(0));
    result.bytes = (5 * cu + 8 * cs) * h * w * sizeof(float);
    record(result);
    return rc;
}
