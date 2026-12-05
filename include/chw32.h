#ifndef YOLO_CHW32_H
#define YOLO_CHW32_H

#include <limits.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* FP32 [ceil(C/32)][H][W][32], one image per call. See docs/chw32.md. */
static inline int chw32_channels(int c) {
    return c > 0 && c <= INT_MAX - 31 ? (c + 31) & ~31 : 0;
}

typedef struct {
    const float *data;
    int channels;
} chw32_view;

void chw32_pack_rgb(const float *rgb_hwc, int h, int w, float *output);
/* Pack disjoint HWC RGB into a 64-byte-aligned CHW32 output. */
void chw32_pack_rgb_omp(const float *rgb_hwc, int h, int w, float *output, int threads);
/* 3-to-32 RGB stem using the existing packed 3x3 weights, stride two, pad one. */
void chw32_stem_rgb(const float *rgb, int h, int w, const float *weights,
                   const float *scale, const float *shift, float *out, int threads);
void chw32_pack_weights(const float *oihw, int ci, int co, int k, float *packed);
void chw32_prepare_bn(const float *mean, const float *variance, const float *gamma,
                      const float *beta, const float *conv_bias, float epsilon,
                      int c, float *scale, float *shift);

/* k is 1 or 3. Stride is 1 for k=1, and 1 or 2 for k=3 (pad one).
 * Both scale and shift are NULL for standalone convolution. Both are supplied
 * for fused convolution + BatchNorm + SiLU. */
void chw32_conv(const float *input, int h, int w, int ci, const float *packed,
                int co, int k, int stride, const float *scale, const float *shift,
                float *output, int threads);
void chw32_bn(const float *input, int h, int w, int c, const float *scale,
              const float *shift, float *output, int threads);
void chw32_silu(const float *input, int h, int w, int c, float *output, int threads);

/* split/concat require whole blocks. split returns two aliases, or -1 on bad
 * arguments. Remaining routines use the shape and alias preconditions in docs. */
int chw32_split(const float *input, int h, int w, int c, int first, chw32_view out[2]);
void chw32_concat(const chw32_view *views, size_t count, int h, int w,
                  float *output, int threads);
void chw32_upsample2(const float *input, int h, int w, int c, float *output, int threads);
void chw32_upconcat2(const float *input, int h, int w, int c,
                     const float *skip, int skip_c, float *output, int threads);
void chw32_add(const float *a, const float *b, int h, int w, int c,
               float *output, int threads);
void chw32_maxpool5(const float *input, int h, int w, int c, float *output, int threads);

#ifdef __cplusplus
}
#endif
#endif
