#ifndef FASTCODE_YOLOV8S_H
#define FASTCODE_YOLOV8S_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { Y8_LAYERS = 22, Y8_KERNELS = 6 };
enum y8_fusion {
    Y8_DIRECT_C2F = 1, Y8_DIRECT_SPPF = 2, Y8_FUSED_TOP_JOIN = 4, Y8_DIRECT_BOTTOM_JOIN = 8
};
typedef struct y8_weights y8_weights;
typedef struct y8_context y8_context;
typedef struct {
    double file_ms, pack_ms;
    size_t packed_bytes;
} y8_weight_info;
typedef int (*y8_trace)(int layer, const float *chw32, int side, int channels, void *data);
typedef struct {
    size_t arena_bytes, peak_live_bytes, input_bytes, avoided_copy_bytes;
    double conv_flops;
} y8_buffer_info;
typedef struct {
    double layer_ms[Y8_LAYERS], kernel_ms[Y8_KERNELS];
    int calls[Y8_KERNELS];
} y8_profile;

/* The weights may be shared across contexts. Keep them alive until the last
 * context is destroyed. Failure returns NULL and sets errno. */
y8_weights *y8_load(const char *path);
void y8_unload(y8_weights *weights);
int y8_weight_stats(const y8_weights *weights, y8_weight_info *info);
y8_context *y8_create(const y8_weights *weights, int side, unsigned flags);
void y8_destroy(y8_context *ctx);
int y8_info(const y8_context *ctx, y8_buffer_info *info);

/* One context per concurrent invocation. The input is a disjoint aligned CHW32
 * RGB block, packed with chw32_pack_rgb. An optional trace pointer is valid for
 * the duration of its callback. A nonzero callback result stops the run. */
int y8_run(y8_context *ctx, const float *rgb, int threads, y8_trace trace,
           void *trace_data, y8_profile *profile);

/* Direct RGB ingress accepts contiguous, normalized [H][W][3] FP32.
 * The input is disjoint from the context, and layer 0 writes CHW32.
 * Callback and feature pointer lifetimes match y8_run. */
int y8_run_rgb(y8_context *ctx, const float *rgb, int threads, y8_trace trace,
               void *trace_data, y8_profile *profile);

/* Layers 15, 18 and 21 live until the next invocation or context destruction.
 * After a failed or interrupted run, the implementation returns NULL. */
const float *y8_feature(const y8_context *ctx, int layer);

/* Benchmark control. Report worker CPU IDs and average empty-region time. */
int y8_openmp_control(int threads, int repeats, int cpus[8], double *us);

#ifdef __cplusplus
}
#endif
#endif
