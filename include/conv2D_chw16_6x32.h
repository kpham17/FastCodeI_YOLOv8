#ifndef FASTCODE_CONV2D_CHW16_6X32_H
#define FASTCODE_CONV2D_CHW16_6X32_H

#include <immintrin.h>
#include <stddef.h>

/*
 * Input and output use [ceil(C / 16)][H][W][16].
 * Packed weights use [ceil(C_out / 16)][ceil(C_in / 16)][KH][KW][16_in][16_out].
 * KH and KW are both 1 for pointwise convolution. For 3x3, KH precedes KW.
 * Input, output, and packed weights must be disjoint and 64-byte aligned.
 * Dimensions and channel counts must be positive. Output padding is zeroed.
 */

enum {
    CHW16_6X32_LANES = 16,
    CHW16_6X32_PIXELS = 6,
    CHW16_6X32_OUTPUT_BLOCKS = 2,
    CHW16_6X32_WEIGHT_TAP = 16 * 16
};

typedef struct {
    int height, width;
    int output_height, output_width;
    int input_channels, output_channels;
    int input_blocks, output_blocks;
    size_t input_plane, output_plane;
    size_t weight_input_block, weight_output_block;
} chw16_6x32_shape;

static inline chw16_6x32_shape chw16_6x32_make_shape(
    int height, int width, int input_channels, int output_channels, int filter, int stride)
{
    chw16_6x32_shape shape;
    shape.height = height;
    shape.width = width;
    shape.output_height = (height - 1) / stride + 1;
    shape.output_width = (width - 1) / stride + 1;
    shape.input_channels = input_channels;
    shape.output_channels = output_channels;
    shape.input_blocks = (input_channels - 1) / CHW16_6X32_LANES + 1;
    shape.output_blocks = (output_channels - 1) / CHW16_6X32_LANES + 1;
    shape.input_plane = (size_t)height * width * CHW16_6X32_LANES;
    shape.output_plane = (size_t)shape.output_height * shape.output_width * CHW16_6X32_LANES;
    shape.weight_input_block = filter * filter * CHW16_6X32_WEIGHT_TAP;
    shape.weight_output_block = (size_t)shape.input_blocks * shape.weight_input_block;
    return shape;
}

static inline __attribute__((always_inline)) void chw16_6x32_zero(
    __m512 sum[CHW16_6X32_PIXELS][CHW16_6X32_OUTPUT_BLOCKS], int pixels, int blocks)
{
    #pragma GCC unroll 6
    for (int p = 0; p < pixels; ++p) {
        sum[p][0] = _mm512_setzero_ps();
        if (blocks == 2) sum[p][1] = _mm512_setzero_ps();
    }
}

static inline __attribute__((always_inline)) void chw16_6x32_accumulate(
    __m512 sum[CHW16_6X32_PIXELS][CHW16_6X32_OUTPUT_BLOCKS],
    const float *input, const float *weights, size_t weight_output_step,
    int input_channels, size_t input_pixel_step, int pixels, int blocks)
{
    for (int ic = 0; ic < input_channels; ++ic) {
        const __m512 w0 = _mm512_load_ps(weights + ic * CHW16_6X32_LANES);
        const __m512 w1 = blocks == 2
            ? _mm512_load_ps(weights + weight_output_step + ic * CHW16_6X32_LANES)
            : _mm512_setzero_ps();

        // Reuse each input broadcast across the two adjacent output-channel planes.
        #pragma GCC unroll 6
        for (int p = 0; p < pixels; ++p) {
            const __m512 x = _mm512_set1_ps(input[p * input_pixel_step + ic]);
            sum[p][0] = _mm512_fmadd_ps(x, w0, sum[p][0]);
            if (blocks == 2) sum[p][1] = _mm512_fmadd_ps(x, w1, sum[p][1]);
        }
    }
}

// Keep the stores inline so the accumulator tile stays in registers.
static inline __attribute__((always_inline)) void chw16_6x32_store(
    const chw16_6x32_shape *shape,
    __m512 sum[CHW16_6X32_PIXELS][CHW16_6X32_OUTPUT_BLOCKS],
    int output_block, size_t output_pixel, float *output, int pixels, int blocks)
{
    #pragma GCC unroll 2
    for (int b = 0; b < blocks; ++b) {
        const int ob = output_block + b;
        const int remaining = shape->output_channels - ob * CHW16_6X32_LANES;
        float *dst = output + ob * shape->output_plane + output_pixel * CHW16_6X32_LANES;
        if (remaining >= CHW16_6X32_LANES) {
            #pragma GCC unroll 6
            for (int p = 0; p < pixels; ++p)
                _mm512_store_ps(dst + p * CHW16_6X32_LANES, sum[p][b]);
        } else {
            const __mmask16 mask = (__mmask16)((1U << remaining) - 1);
            #pragma GCC unroll 6
            for (int p = 0; p < pixels; ++p)
                _mm512_store_ps(dst + p * CHW16_6X32_LANES, _mm512_maskz_mov_ps(mask, sum[p][b]));
        }
    }
}

static inline __attribute__((always_inline)) void chw16_6x32_point_tile(
    const chw16_6x32_shape *shape, const float *input, const float *weights,
    float *output, int output_block, size_t pixel, int pixels, int blocks)
{
    __m512 sum[CHW16_6X32_PIXELS][CHW16_6X32_OUTPUT_BLOCKS];
    chw16_6x32_zero(sum, pixels, blocks);
    for (int ib = 0; ib < shape->input_blocks; ++ib) {
        const int remaining = shape->input_channels - ib * CHW16_6X32_LANES;
        const int channels = remaining < CHW16_6X32_LANES ? remaining : CHW16_6X32_LANES;
        const float *in = input + ib * shape->input_plane + pixel * CHW16_6X32_LANES;
        const float *w = weights + output_block * shape->weight_output_block
                         + ib * shape->weight_input_block;
        chw16_6x32_accumulate(sum, in, w, shape->weight_output_block, channels,
                              CHW16_6X32_LANES, pixels, blocks);
    }
    chw16_6x32_store(shape, sum, output_block, pixel, output, pixels, blocks);
}

static inline __attribute__((always_inline)) void chw16_6x32_point_group(
    const chw16_6x32_shape *shape, const float *input, const float *weights,
    float *output, int output_block, int blocks)
{
    const size_t pixels = (size_t)shape->height * shape->width;
    size_t p = 0;
    for (; p + CHW16_6X32_PIXELS <= pixels; p += CHW16_6X32_PIXELS)
        chw16_6x32_point_tile(shape, input, weights, output, output_block, p, CHW16_6X32_PIXELS, blocks);
    for (; p < pixels; ++p)
        chw16_6x32_point_tile(shape, input, weights, output, output_block, p, 1, blocks);
}

static inline __attribute__((always_inline)) void chw16_6x32_spatial_tile(
    const chw16_6x32_shape *shape, const float *input, const float *weights,
    float *output, int output_block, int oh, int ow, int stride,
    int pixels, int blocks, int boundary)
{
    __m512 sum[CHW16_6X32_PIXELS][CHW16_6X32_OUTPUT_BLOCKS];
    chw16_6x32_zero(sum, pixels, blocks);
    for (int ib = 0; ib < shape->input_blocks; ++ib) {
        const int remaining = shape->input_channels - ib * CHW16_6X32_LANES;
        const int channels = remaining < CHW16_6X32_LANES ? remaining : CHW16_6X32_LANES;
        const float *in = input + ib * shape->input_plane;
        const float *w = weights + output_block * shape->weight_output_block
                         + ib * shape->weight_input_block;
        for (int kh = 0; kh < 3; ++kh) {
            const int ih = oh * stride - 1 + kh;
            if (boundary && (ih < 0 || ih >= shape->height)) continue;
            for (int kw = 0; kw < 3; ++kw) {
                const int iw = ow * stride - 1 + kw;
                if (boundary && (iw < 0 || iw >= shape->width)) continue;
                const size_t pixel = (size_t)ih * shape->width + iw;
                chw16_6x32_accumulate(sum, in + pixel * CHW16_6X32_LANES,
                                      w + (kh * 3 + kw) * CHW16_6X32_WEIGHT_TAP,
                                      shape->weight_output_block, channels,
                                      stride * CHW16_6X32_LANES, pixels, blocks);
            }
        }
    }
    chw16_6x32_store(shape, sum, output_block, (size_t)oh * shape->output_width + ow,
                     output, pixels, blocks);
}

static inline __attribute__((always_inline)) void chw16_6x32_spatial_group(
    const chw16_6x32_shape *shape, const float *input, const float *weights,
    float *output, int output_block, int stride, int blocks)
{
    for (int oh = 0; oh < shape->output_height; ++oh) {
        int ow = 0;
        if (oh * stride > 0 && oh * stride + 1 < shape->height) {
            chw16_6x32_spatial_tile(shape, input, weights, output, output_block,
                                    oh, ow++, stride, 1, blocks, 1);
            // An interior tile can load all nine taps without checking each pixel.
            for (; ow <= shape->output_width - CHW16_6X32_PIXELS &&
                   ((size_t)ow + CHW16_6X32_PIXELS - 1) * stride + 1 < (size_t)shape->width;
                 ow += CHW16_6X32_PIXELS)
                chw16_6x32_spatial_tile(shape, input, weights, output, output_block,
                                        oh, ow, stride, CHW16_6X32_PIXELS, blocks, 0);
        }
        for (; ow < shape->output_width; ++ow)
            chw16_6x32_spatial_tile(shape, input, weights, output, output_block,
                                    oh, ow, stride, 1, blocks, 1);
    }
}

static inline void conv_1x1_chwc_yolo_flat_6x32(
    const float *__restrict__ input, int H, int W, int input_C,
    const float *__restrict__ kernel, int output_C, float *__restrict__ output)
{
    const chw16_6x32_shape shape = chw16_6x32_make_shape(H, W, input_C, output_C, 1, 1);
    int ob = 0;
    for (; ob + 1 < shape.output_blocks; ob += 2)
        chw16_6x32_point_group(&shape, input, kernel, output, ob, 2);
    if (ob < shape.output_blocks)
        chw16_6x32_point_group(&shape, input, kernel, output, ob, 1);
}

// With padding 1, the output shape is ceil(H / stride) by ceil(W / stride).
static inline void conv_3x3_chwc_yolo_tail_6x32(
    const float *__restrict__ input, int H, int W, int input_C,
    const float *__restrict__ kernel, int output_C, int stride, float *__restrict__ output)
{
    if (stride != 1 && stride != 2) return;
    const chw16_6x32_shape shape = chw16_6x32_make_shape(H, W, input_C, output_C, 3, stride);
    int ob = 0;
    if (stride == 1) {
        for (; ob + 1 < shape.output_blocks; ob += 2)
            chw16_6x32_spatial_group(&shape, input, kernel, output, ob, 1, 2);
        if (ob < shape.output_blocks)
            chw16_6x32_spatial_group(&shape, input, kernel, output, ob, 1, 1);
    } else {
        for (; ob + 1 < shape.output_blocks; ob += 2)
            chw16_6x32_spatial_group(&shape, input, kernel, output, ob, 2, 2);
        if (ob < shape.output_blocks)
            chw16_6x32_spatial_group(&shape, input, kernel, output, ob, 2, 1);
    }
}

#endif
