#ifndef FASTCODE_CONV2D_CHW16_6X32_H
#define FASTCODE_CONV2D_CHW16_6X32_H

#include <immintrin.h>
#include <stdbool.h>
#include <stddef.h>

// Requirements:
// 1. Input, output, and kernel must be disjoint and 64-byte aligned.
// 2. Input and output use [ceil(C / 16)][H * W][16] with positive dimensions.
// 3. Packed weights use [out block][in block][KH][KW][16_in][16_out].
//    KH and KW are both 1 for 1x1. For 3x3, KH precedes KW.
// 4. Use logical channel counts. Inactive output lanes are written as zero.

static inline __attribute__((always_inline)) void conv_1x1_chwc_yolo_6x32_blocks(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int first_ob, int end_ob, bool has_hi,
    float* __restrict__ output
) {
    const size_t spatial_dim = (size_t)H * W;
    const int in_blocks = (input_C - 1) / 16 + 1;
    const int last_in_channels = input_C - (in_blocks - 1) * 16;

    const int pixel_stride = 16;
    const int k_ch_block_stride = 256;
    const size_t spatial_stride = spatial_dim * pixel_stride;
    const size_t k_ob_stride = (size_t)in_blocks * k_ch_block_stride;

    // Blocks stay separate in memory. Pair them only in the register tile.
    for (int ob = first_ob; ob < end_ob; ob += 2) {
        const int remaining = output_C - ob * pixel_stride;
        const __mmask16 out_mask = remaining >= 16 ? 0xffff : (1u << remaining) - 1;
        const __mmask16 out_mask_hi = !has_hi || remaining >= 32 ? 0xffff : (1u << (remaining - 16)) - 1;
        float* out_ob_ptr = output + ob * spatial_stride;
        float* out_ob_hi_ptr = has_hi ? out_ob_ptr + spatial_stride : out_ob_ptr;
        const float* k_ob_ptr = kernel + ob * k_ob_stride;
        const float* k_ob_hi_ptr = has_hi ? k_ob_ptr + k_ob_stride : k_ob_ptr;
        size_t s = 0;

        // 1. MAIN TILE: six pixels, with one ZMM per pixel in each output block.
        for (; s + 6 <= spatial_dim; s += 6) {
            __m512 z0 = _mm512_setzero_ps();
            __m512 z1 = _mm512_setzero_ps();
            __m512 z2 = _mm512_setzero_ps();
            __m512 z3 = _mm512_setzero_ps();
            __m512 z4 = _mm512_setzero_ps();
            __m512 z5 = _mm512_setzero_ps();
            __m512 z0_hi = _mm512_setzero_ps();
            __m512 z1_hi = _mm512_setzero_ps();
            __m512 z2_hi = _mm512_setzero_ps();
            __m512 z3_hi = _mm512_setzero_ps();
            __m512 z4_hi = _mm512_setzero_ps();
            __m512 z5_hi = _mm512_setzero_ps();

            // Each input broadcast feeds both output blocks.
            for (int ib = 0; ib < in_blocks; ++ib) {
                const int channels = ib == in_blocks - 1 ? last_in_channels : 16;
                const float* in_ch_ptr = input + ib * spatial_stride + s * pixel_stride;
                const float* k_ic_ptr = k_ob_ptr + ib * k_ch_block_stride;
                const float* k_ic_hi_ptr = k_ob_hi_ptr + ib * k_ch_block_stride;

                for (int ic = 0; ic < channels; ++ic) {
                    __m512 w0 = _mm512_load_ps(k_ic_ptr + ic * pixel_stride);
                    __m512 v0 = _mm512_set1_ps(in_ch_ptr[ic]);
                    __m512 v1 = _mm512_set1_ps(in_ch_ptr[1 * pixel_stride + ic]);
                    __m512 v2 = _mm512_set1_ps(in_ch_ptr[2 * pixel_stride + ic]);
                    __m512 v3 = _mm512_set1_ps(in_ch_ptr[3 * pixel_stride + ic]);
                    __m512 v4 = _mm512_set1_ps(in_ch_ptr[4 * pixel_stride + ic]);
                    __m512 v5 = _mm512_set1_ps(in_ch_ptr[5 * pixel_stride + ic]);

                    z0 = _mm512_fmadd_ps(v0, w0, z0);
                    z1 = _mm512_fmadd_ps(v1, w0, z1);
                    z2 = _mm512_fmadd_ps(v2, w0, z2);
                    z3 = _mm512_fmadd_ps(v3, w0, z3);
                    z4 = _mm512_fmadd_ps(v4, w0, z4);
                    z5 = _mm512_fmadd_ps(v5, w0, z5);
                    if (has_hi) {
                        __m512 w1 = _mm512_load_ps(k_ic_hi_ptr + ic * pixel_stride);
                        z0_hi = _mm512_fmadd_ps(v0, w1, z0_hi);
                        z1_hi = _mm512_fmadd_ps(v1, w1, z1_hi);
                        z2_hi = _mm512_fmadd_ps(v2, w1, z2_hi);
                        z3_hi = _mm512_fmadd_ps(v3, w1, z3_hi);
                        z4_hi = _mm512_fmadd_ps(v4, w1, z4_hi);
                        z5_hi = _mm512_fmadd_ps(v5, w1, z5_hi);
                    }
                }
            }

            float* out_tile_ptr = out_ob_ptr + s * pixel_stride;
            float* out_tile_hi_ptr = out_ob_hi_ptr + s * pixel_stride;
            if (out_mask != 0xffff) {
                z0 = _mm512_maskz_mov_ps(out_mask, z0);
                z1 = _mm512_maskz_mov_ps(out_mask, z1);
                z2 = _mm512_maskz_mov_ps(out_mask, z2);
                z3 = _mm512_maskz_mov_ps(out_mask, z3);
                z4 = _mm512_maskz_mov_ps(out_mask, z4);
                z5 = _mm512_maskz_mov_ps(out_mask, z5);
            }
            _mm512_store_ps(out_tile_ptr, z0);
            _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
            _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
            _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);
            _mm512_store_ps(out_tile_ptr + 4 * pixel_stride, z4);
            _mm512_store_ps(out_tile_ptr + 5 * pixel_stride, z5);

            if (has_hi) {
                if (out_mask_hi != 0xffff) {
                    z0_hi = _mm512_maskz_mov_ps(out_mask_hi, z0_hi);
                    z1_hi = _mm512_maskz_mov_ps(out_mask_hi, z1_hi);
                    z2_hi = _mm512_maskz_mov_ps(out_mask_hi, z2_hi);
                    z3_hi = _mm512_maskz_mov_ps(out_mask_hi, z3_hi);
                    z4_hi = _mm512_maskz_mov_ps(out_mask_hi, z4_hi);
                    z5_hi = _mm512_maskz_mov_ps(out_mask_hi, z5_hi);
                }
                _mm512_store_ps(out_tile_hi_ptr, z0_hi);
                _mm512_store_ps(out_tile_hi_ptr + 1 * pixel_stride, z1_hi);
                _mm512_store_ps(out_tile_hi_ptr + 2 * pixel_stride, z2_hi);
                _mm512_store_ps(out_tile_hi_ptr + 3 * pixel_stride, z3_hi);
                _mm512_store_ps(out_tile_hi_ptr + 4 * pixel_stride, z4_hi);
                _mm512_store_ps(out_tile_hi_ptr + 5 * pixel_stride, z5_hi);
            }
        }

        // 2. SPATIAL TAIL: process the remaining zero to five pixels.
        for (; s < spatial_dim; ++s) {
            __m512 z0 = _mm512_setzero_ps();
            __m512 z0_hi = _mm512_setzero_ps();
            for (int ib = 0; ib < in_blocks; ++ib) {
                const int channels = ib == in_blocks - 1 ? last_in_channels : 16;
                const float* in_ch_ptr = input + ib * spatial_stride + s * pixel_stride;
                const float* k_ic_ptr = k_ob_ptr + ib * k_ch_block_stride;
                const float* k_ic_hi_ptr = k_ob_hi_ptr + ib * k_ch_block_stride;

                for (int ic = 0; ic < channels; ++ic) {
                    __m512 w0 = _mm512_load_ps(k_ic_ptr + ic * pixel_stride);
                    __m512 v0 = _mm512_set1_ps(in_ch_ptr[ic]);

                    z0 = _mm512_fmadd_ps(v0, w0, z0);
                    if (has_hi) {
                        __m512 w1 = _mm512_load_ps(k_ic_hi_ptr + ic * pixel_stride);
                        z0_hi = _mm512_fmadd_ps(v0, w1, z0_hi);
                    }
                }
            }

            float* out_tile_ptr = out_ob_ptr + s * pixel_stride;
            float* out_tile_hi_ptr = out_ob_hi_ptr + s * pixel_stride;
            if (out_mask != 0xffff) {
                z0 = _mm512_maskz_mov_ps(out_mask, z0);
            }
            _mm512_store_ps(out_tile_ptr, z0);

            if (has_hi) {
                if (out_mask_hi != 0xffff) {
                    z0_hi = _mm512_maskz_mov_ps(out_mask_hi, z0_hi);
                }
                _mm512_store_ps(out_tile_hi_ptr, z0_hi);
            }
        }
    }
}

static inline __attribute__((always_inline)) void conv_3x3_chwc_yolo_6x32_blocks(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride,
    int first_ob, int end_ob, bool has_hi,
    float* __restrict__ output
) {
    const int in_blocks = (input_C - 1) / 16 + 1;
    const int last_in_channels = input_C - (in_blocks - 1) * 16;
    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;

    // Strides are in floats, except for stride, which is in pixels.
    const int pixel_stride = 16;
    const size_t row_stride = (size_t)W * pixel_stride;
    const size_t spatial_plane_stride = (size_t)H * row_stride;
    const size_t out_plane_stride = (size_t)out_H * out_W * pixel_stride;
    const int input_step = stride * pixel_stride;
    const int tap_stride = 256;
    const int k_ch_block_stride = 9 * tap_stride;
    const size_t k_ob_stride = (size_t)in_blocks * k_ch_block_stride;

    for (int ob = first_ob; ob < end_ob; ob += 2) {
        const int remaining = output_C - ob * pixel_stride;
        const __mmask16 out_mask = remaining >= 16 ? 0xffff : (1u << remaining) - 1;
        const __mmask16 out_mask_hi = !has_hi || remaining >= 32 ? 0xffff : (1u << (remaining - 16)) - 1;
        float* out_ob_ptr = output + ob * out_plane_stride;
        float* out_ob_hi_ptr = has_hi ? out_ob_ptr + out_plane_stride : out_ob_ptr;
        const float* k_ob_ptr = kernel + ob * k_ob_stride;
        const float* k_ob_hi_ptr = has_hi ? k_ob_ptr + k_ob_stride : k_ob_ptr;
        for (int oh = 0; oh < out_H; ++oh) {
            const int center_h = oh * stride;
            const bool interior_row = center_h > 0 && center_h < H - 1;
            for (int ow = 0; ow < out_W;) {
                const int center_w = ow * stride;
                const size_t s = (size_t)oh * out_W + ow;
                float* out_tile_ptr = out_ob_ptr + s * pixel_stride;
                float* out_tile_hi_ptr = out_ob_hi_ptr + s * pixel_stride;

                // Use the full tile only when all six 3x3 windows are in bounds.
                if (interior_row && center_w > 0 &&
                    (size_t)center_w + 5 * stride < (size_t)(W - 1)) {
                    __m512 z0 = _mm512_setzero_ps();
                    __m512 z1 = _mm512_setzero_ps();
                    __m512 z2 = _mm512_setzero_ps();
                    __m512 z3 = _mm512_setzero_ps();
                    __m512 z4 = _mm512_setzero_ps();
                    __m512 z5 = _mm512_setzero_ps();
                    __m512 z0_hi = _mm512_setzero_ps();
                    __m512 z1_hi = _mm512_setzero_ps();
                    __m512 z2_hi = _mm512_setzero_ps();
                    __m512 z3_hi = _mm512_setzero_ps();
                    __m512 z4_hi = _mm512_setzero_ps();
                    __m512 z5_hi = _mm512_setzero_ps();

                    for (int ib = 0; ib < in_blocks; ++ib) {
                        const int channels = ib == in_blocks - 1 ? last_in_channels : 16;
                        const float* in_ch_ptr = input + ib * spatial_plane_stride;
                        const float* k_ch_ptr = k_ob_ptr + ib * k_ch_block_stride;
                        const float* k_ch_hi_ptr = k_ob_hi_ptr + ib * k_ch_block_stride;

                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = center_h - 1 + kh;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = center_w - 1 + kw;
                                const float* in_tile_ptr = in_ch_ptr + (size_t)ih * row_stride + (size_t)iw * pixel_stride;
                                const int tap = (kh * 3 + kw) * tap_stride;

                                const float* k_ic_ptr = k_ch_ptr + tap;
                                const float* k_ic_hi_ptr = k_ch_hi_ptr + tap;
                                for (int ic = 0; ic < channels; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k_ic_ptr + ic * pixel_stride);
                                    __m512 v0 = _mm512_set1_ps(in_tile_ptr[ic]);
                                    __m512 v1 = _mm512_set1_ps(in_tile_ptr[1 * input_step + ic]);
                                    __m512 v2 = _mm512_set1_ps(in_tile_ptr[2 * input_step + ic]);
                                    __m512 v3 = _mm512_set1_ps(in_tile_ptr[3 * input_step + ic]);
                                    __m512 v4 = _mm512_set1_ps(in_tile_ptr[4 * input_step + ic]);
                                    __m512 v5 = _mm512_set1_ps(in_tile_ptr[5 * input_step + ic]);

                                    z0 = _mm512_fmadd_ps(v0, w0, z0);
                                    z1 = _mm512_fmadd_ps(v1, w0, z1);
                                    z2 = _mm512_fmadd_ps(v2, w0, z2);
                                    z3 = _mm512_fmadd_ps(v3, w0, z3);
                                    z4 = _mm512_fmadd_ps(v4, w0, z4);
                                    z5 = _mm512_fmadd_ps(v5, w0, z5);
                                    if (has_hi) {
                                        __m512 w1 = _mm512_load_ps(k_ic_hi_ptr + ic * pixel_stride);
                                        z0_hi = _mm512_fmadd_ps(v0, w1, z0_hi);
                                        z1_hi = _mm512_fmadd_ps(v1, w1, z1_hi);
                                        z2_hi = _mm512_fmadd_ps(v2, w1, z2_hi);
                                        z3_hi = _mm512_fmadd_ps(v3, w1, z3_hi);
                                        z4_hi = _mm512_fmadd_ps(v4, w1, z4_hi);
                                        z5_hi = _mm512_fmadd_ps(v5, w1, z5_hi);
                                    }
                                }
                            }
                        }
                    }

                    if (out_mask != 0xffff) {
                        z0 = _mm512_maskz_mov_ps(out_mask, z0);
                        z1 = _mm512_maskz_mov_ps(out_mask, z1);
                        z2 = _mm512_maskz_mov_ps(out_mask, z2);
                        z3 = _mm512_maskz_mov_ps(out_mask, z3);
                        z4 = _mm512_maskz_mov_ps(out_mask, z4);
                        z5 = _mm512_maskz_mov_ps(out_mask, z5);
                    }
                    _mm512_store_ps(out_tile_ptr, z0);
                    _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
                    _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
                    _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);
                    _mm512_store_ps(out_tile_ptr + 4 * pixel_stride, z4);
                    _mm512_store_ps(out_tile_ptr + 5 * pixel_stride, z5);

                    if (has_hi) {
                        if (out_mask_hi != 0xffff) {
                            z0_hi = _mm512_maskz_mov_ps(out_mask_hi, z0_hi);
                            z1_hi = _mm512_maskz_mov_ps(out_mask_hi, z1_hi);
                            z2_hi = _mm512_maskz_mov_ps(out_mask_hi, z2_hi);
                            z3_hi = _mm512_maskz_mov_ps(out_mask_hi, z3_hi);
                            z4_hi = _mm512_maskz_mov_ps(out_mask_hi, z4_hi);
                            z5_hi = _mm512_maskz_mov_ps(out_mask_hi, z5_hi);
                        }
                        _mm512_store_ps(out_tile_hi_ptr, z0_hi);
                        _mm512_store_ps(out_tile_hi_ptr + 1 * pixel_stride, z1_hi);
                        _mm512_store_ps(out_tile_hi_ptr + 2 * pixel_stride, z2_hi);
                        _mm512_store_ps(out_tile_hi_ptr + 3 * pixel_stride, z3_hi);
                        _mm512_store_ps(out_tile_hi_ptr + 4 * pixel_stride, z4_hi);
                        _mm512_store_ps(out_tile_hi_ptr + 5 * pixel_stride, z5_hi);
                    }
                    ow += 6;
                } else {
                    // Boundary and spatial tail: one pixel, skipping padded taps.
                    __m512 z0 = _mm512_setzero_ps();
                    __m512 z0_hi = _mm512_setzero_ps();
                    for (int ib = 0; ib < in_blocks; ++ib) {
                        const int channels = ib == in_blocks - 1 ? last_in_channels : 16;
                        const float* in_ch_ptr = input + ib * spatial_plane_stride;
                        const float* k_ch_ptr = k_ob_ptr + ib * k_ch_block_stride;
                        const float* k_ch_hi_ptr = k_ob_hi_ptr + ib * k_ch_block_stride;

                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = center_h - 1 + kh;
                            if (ih < 0 || ih >= H) continue;
                            for (int kw = 0; kw < 3; ++kw) {
                                const int iw = center_w - 1 + kw;
                                if (iw < 0 || iw >= W) continue;
                                const float* in_tile_ptr = in_ch_ptr + (size_t)ih * row_stride + (size_t)iw * pixel_stride;
                                const int tap = (kh * 3 + kw) * tap_stride;

                                const float* k_ic_ptr = k_ch_ptr + tap;
                                const float* k_ic_hi_ptr = k_ch_hi_ptr + tap;
                                for (int ic = 0; ic < channels; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k_ic_ptr + ic * pixel_stride);
                                    __m512 v0 = _mm512_set1_ps(in_tile_ptr[ic]);

                                    z0 = _mm512_fmadd_ps(v0, w0, z0);
                                    if (has_hi) {
                                        __m512 w1 = _mm512_load_ps(k_ic_hi_ptr + ic * pixel_stride);
                                        z0_hi = _mm512_fmadd_ps(v0, w1, z0_hi);
                                    }
                                }
                            }
                        }
                    }

                    if (out_mask != 0xffff) {
                        z0 = _mm512_maskz_mov_ps(out_mask, z0);
                    }
                    _mm512_store_ps(out_tile_ptr, z0);

                    if (has_hi) {
                        if (out_mask_hi != 0xffff) {
                            z0_hi = _mm512_maskz_mov_ps(out_mask_hi, z0_hi);
                        }
                        _mm512_store_ps(out_tile_hi_ptr, z0_hi);
                    }
                    ++ow;
                }
            }
        }
    }
}

// Dispatch pairs and the final single block separately so the inner loops
// know whether they need the second set of accumulators.
static inline void conv_1x1_chwc_yolo_flat_6x32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    float* __restrict__ output
) {
    const int out_blocks = (output_C - 1) / 16 + 1;
    const int paired_blocks = out_blocks & ~1;

    conv_1x1_chwc_yolo_6x32_blocks(input, H, W, input_C, kernel, output_C,
                                    0, paired_blocks, true, output);
    if (paired_blocks < out_blocks) {
        conv_1x1_chwc_yolo_6x32_blocks(input, H, W, input_C, kernel, output_C,
                                        paired_blocks, out_blocks, false, output);
    }
}

// With padding 1, the output is ceil(H / stride) by ceil(W / stride).
static inline void conv_3x3_chwc_yolo_tail_6x32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride,
    float* __restrict__ output
) {
    if (stride != 1 && stride != 2) return;

    const int out_blocks = (output_C - 1) / 16 + 1;
    const int paired_blocks = out_blocks & ~1;

    conv_3x3_chwc_yolo_6x32_blocks(input, H, W, input_C, kernel, output_C, stride,
                                    0, paired_blocks, true, output);
    if (paired_blocks < out_blocks) {
        conv_3x3_chwc_yolo_6x32_blocks(input, H, W, input_C, kernel, output_C, stride,
                                        paired_blocks, out_blocks, false, output);
    }
}

#endif
