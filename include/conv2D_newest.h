#ifndef FASTCODE_CONV2D_NEWEST_H
#define FASTCODE_CONV2D_NEWEST_H

#include "memory_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int input_channels, output_channels, kernel_size, stride;
} conv2d_spec;

typedef struct {
    int height, width;
    size_t input_count, output_count;
} conv2d_extent;

/* 1x1 stride 1, or 3x3 stride 1/2 with zero pad 1. RGB is logical
 * 3 channels, stored as one 16-lane block. Other Cin must be a multiple
 * of 16. Cout must be a multiple of 32. Returns a memory_status. */
int conv2d_output_shape(conv2d_spec spec, int height, int width, conv2d_extent *out);
size_t conv2d_packed_count(conv2d_spec spec);

/* The CHW32 packer pads RGB to 32; other channel counts must be whole blocks. */
int conv2d_pack_chw32(int channels, int height, int width, const float *chw,
                     size_t chw_count, float *blocked, size_t blocked_count);

/* Source is dense CHW or OIHW respectively. Destination is 64-byte aligned.
 * Capacities are in floats. Source and destination must be disjoint. */
int conv2d_pack_chw16(int channels, int height, int width, const float *chw,
                     size_t chw_count, float *blocked, size_t blocked_count);
int conv2d_pack_oihw(conv2d_spec spec, const float *weights, size_t weight_count,
                    float *packed, size_t packed_count);

/* All buffers are 64-byte aligned, with output disjoint from both inputs.
 * Direct block-aligned views are allowed. No allocation. */
int conv2d_forward(conv2d_spec spec, int height, int width,
                   const float *input, size_t input_count,
                   const float *packed, size_t packed_count,
                   float *output, size_t output_count);

#ifdef __cplusplus
}
#endif

#ifdef FASTCODE_CONV2D_IMPLEMENTATION
#include <immintrin.h>
#include <stdlib.h>
#include <stdbool.h>

// Requirements:
// 1. input, output, and kernel pointers MUST be 64-byte aligned
// 2. input_C is the physical channel count, output_C is a multiple of 32
// 3. Input Layout:  [C_in / 16, H * W, 16]
// 4. Output Layout: [C_out / 16, H * W, 16]
// 5. Kernel Layout: [C_out / 16, C_in / 16, 16_in, 16_out]

static void conv_1x1_chwc_yolo_flat_6x32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    float* __restrict__ output
) {
    const size_t spatial_dim = (size_t)H * W;
    const int in_blocks   = input_C >> 4;   // C_in / 16
    const int out_blocks  = output_C >> 4;  // C_out / 16 (strictly even)

    const int pixel_stride      = 16;
    const int k_ch_block_stride = 256; // 16_in x 16_out weights
    const size_t k_ob_stride       = (size_t)in_blocks * k_ch_block_stride;
    const size_t spatial_stride    = spatial_dim * 16;

    float* out_ob0_ptr = output;

    for (int ob = 0; ob < out_blocks; ob += 2) {
        size_t s = 0;
        float* out_tile0_ptr = out_ob0_ptr;
        float* out_tile1_ptr = out_ob0_ptr + spatial_stride;

        // 1. MAIN TILE LOOP: 6 spatial pixels x 32 output channels
        for (; spatial_dim - s >= 6; s += 6) {
            __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
            __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();
            __m512 z2_0 = _mm512_setzero_ps(), z2_1 = _mm512_setzero_ps();
            __m512 z3_0 = _mm512_setzero_ps(), z3_1 = _mm512_setzero_ps();
            __m512 z4_0 = _mm512_setzero_ps(), z4_1 = _mm512_setzero_ps();
            __m512 z5_0 = _mm512_setzero_ps(), z5_1 = _mm512_setzero_ps();


            const float* k0_ch_ptr = kernel + ob * k_ob_stride;
            const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

            for (int ib = 0; ib < in_blocks; ++ib) {
                const float* in_ch_ptr = input + ib * spatial_stride + s * pixel_stride;
                const float* in_p0 = in_ch_ptr + 0 * pixel_stride;
                const float* in_p1 = in_ch_ptr + 1 * pixel_stride;
                const float* in_p2 = in_ch_ptr + 2 * pixel_stride;
                const float* in_p3 = in_ch_ptr + 3 * pixel_stride;
                const float* in_p4 = in_ch_ptr + 4 * pixel_stride;
                const float* in_p5 = in_ch_ptr + 5 * pixel_stride;

                const float* k0_ic_ptr = k0_ch_ptr;
                const float* k1_ic_ptr = k1_ch_ptr;

                #pragma GCC unroll 16
                for (int ic = 0; ic < 16; ++ic) {
                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                    z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);
                    z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);
                    z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);

                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                    z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w0, z3_0);
                    z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p4[ic]), w0, z4_0);
                    z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p5[ic]), w0, z5_0);

                    z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                    z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1);
                    z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w1, z2_1);
                    z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w1, z3_1);
                    z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p4[ic]), w1, z4_1);
                    z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p5[ic]), w1, z5_1);

                    k0_ic_ptr += 16;
                    k1_ic_ptr += 16;
                }

                k0_ch_ptr += k_ch_block_stride;
                k1_ch_ptr += k_ch_block_stride;
            }

            _mm512_store_ps(out_tile0_ptr + 0 * pixel_stride, z0_0);
            _mm512_store_ps(out_tile1_ptr + 0 * pixel_stride, z0_1);

            _mm512_store_ps(out_tile0_ptr + 1 * pixel_stride, z1_0);
            _mm512_store_ps(out_tile1_ptr + 1 * pixel_stride, z1_1);

            _mm512_store_ps(out_tile0_ptr + 2 * pixel_stride, z2_0);
            _mm512_store_ps(out_tile1_ptr + 2 * pixel_stride, z2_1);

            _mm512_store_ps(out_tile0_ptr + 3 * pixel_stride, z3_0);
            _mm512_store_ps(out_tile1_ptr + 3 * pixel_stride, z3_1);

            _mm512_store_ps(out_tile0_ptr + 4 * pixel_stride, z4_0);
            _mm512_store_ps(out_tile1_ptr + 4 * pixel_stride, z4_1);

            _mm512_store_ps(out_tile0_ptr + 5 * pixel_stride, z5_0);
            _mm512_store_ps(out_tile1_ptr + 5 * pixel_stride, z5_1);

            out_tile0_ptr += 6 * pixel_stride;
            out_tile1_ptr += 6 * pixel_stride;
        }

        // 2. FIXED TAIL: (Always executes 4 remaining pixels for YOLO)
        __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
        __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();
        __m512 z2_0 = _mm512_setzero_ps(), z2_1 = _mm512_setzero_ps();
        __m512 z3_0 = _mm512_setzero_ps(), z3_1 = _mm512_setzero_ps();


        const float* k0_ch_ptr = kernel + ob * k_ob_stride;
        const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

        for (int ib = 0; ib < in_blocks; ++ib) {
            const float* in_ch_ptr = input + ib * spatial_stride + s * pixel_stride;
            const float* in_p0 = in_ch_ptr + 0 * pixel_stride;
            const float* in_p1 = in_ch_ptr + 1 * pixel_stride;
            const float* in_p2 = in_ch_ptr + 2 * pixel_stride;
            const float* in_p3 = in_ch_ptr + 3 * pixel_stride;

            const float* k0_ic_ptr = k0_ch_ptr;
            const float* k1_ic_ptr = k1_ch_ptr;

            #pragma GCC unroll 16
            for (int ic = 0; ic < 16; ++ic) {
                __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);

                __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w0, z3_0);

                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w1, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w1, z3_1);

                k0_ic_ptr += 16;
                k1_ic_ptr += 16;
            }

            k0_ch_ptr += k_ch_block_stride;
            k1_ch_ptr += k_ch_block_stride;
        }

        _mm512_store_ps(out_tile0_ptr + 0 * pixel_stride, z0_0);
        _mm512_store_ps(out_tile1_ptr + 0 * pixel_stride, z0_1);

        _mm512_store_ps(out_tile0_ptr + 1 * pixel_stride, z1_0);
        _mm512_store_ps(out_tile1_ptr + 1 * pixel_stride, z1_1);

        _mm512_store_ps(out_tile0_ptr + 2 * pixel_stride, z2_0);
        _mm512_store_ps(out_tile1_ptr + 2 * pixel_stride, z2_1);

        _mm512_store_ps(out_tile0_ptr + 3 * pixel_stride, z3_0);
        _mm512_store_ps(out_tile1_ptr + 3 * pixel_stride, z3_1);

        out_ob0_ptr += 2 * spatial_stride;
    }
}

static void conv_3x3_chwc_yolo_tail_6x32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride,
    float* __restrict__ output
) {
    int in_blocks  = input_C >> 4;   // C_in / 16
    int out_blocks = output_C >> 4;  // C_out / 16 (strictly even)

    int out_H = (H - 1) / stride + 1;
    int out_W = (W - 1) / stride + 1;

    // Stride constants (in float units)
    const size_t spatial_plane_stride = (size_t)H * W * 16;
    const size_t row_stride        = (size_t)W * 16;
    const int pixel_stride         = 16;
    const int tap_stride           = 256;
    const int k_ch_block_stride    = 9 * 256;
    const size_t k_ob_stride          = (size_t)in_blocks * k_ch_block_stride;
    const size_t out_plane_stride  = (size_t)out_H * out_W * 16;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    // Pre-calculate remainder (YOLO guarantees w_left is either 2 or 4)
    int w_left = out_W % 6;

    float* out_ob0_ptr = output;

    for (int ob = 0; ob < out_blocks; ob += 2) {
        float* out_row0_ptr = out_ob0_ptr;
        float* out_row1_ptr = out_ob0_ptr + out_plane_stride;

        for (int oh = 0; oh < out_H; ++oh) {
            int ow = 0;
            int ih_base = oh * stride;
            float* out_tile0_ptr = out_row0_ptr;
            float* out_tile1_ptr = out_row1_ptr;

            // 1. MAIN TILE LOOP (6 pixels x 32 output channels)
            for (; ow <= out_W - 6; ow += 6) {
                __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
                __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();
                __m512 z2_0 = _mm512_setzero_ps(), z2_1 = _mm512_setzero_ps();
                __m512 z3_0 = _mm512_setzero_ps(), z3_1 = _mm512_setzero_ps();
                __m512 z4_0 = _mm512_setzero_ps(), z4_1 = _mm512_setzero_ps();
                __m512 z5_0 = _mm512_setzero_ps(), z5_1 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k0_ch_ptr = kernel + ob * k_ob_stride;
                const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k0_row_ptr = k0_ch_ptr;
                    const float* k1_row_ptr = k1_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + (kh - 1);

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + (kw - 1);
                                bool iw0_valid = (iw0 >= 0);
                                int safe_iw0  = iw0_valid ? iw0 : 0;
                                __mmask16 m0  = iw0_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (size_t)safe_iw0 * pixel_stride;
                                const float* in_p1 = in_row_ptr + (size_t)(iw_base + 1 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (size_t)(iw_base + 2 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p3 = in_row_ptr + (size_t)(iw_base + 3 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p4 = in_row_ptr + (size_t)(iw_base + 4 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p5 = in_row_ptr + (size_t)(iw_base + 5 * stride + (kw - 1)) * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma GCC unroll 16
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0, m0);
                                    z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);
                                    z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w0, z3_0);
                                    z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p4[ic]), w0, z4_0);
                                    z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p5[ic]), w0, z5_0);

                                    z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1, m0);
                                    z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1);
                                    z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w1, z2_1);
                                    z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w1, z3_1);
                                    z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p4[ic]), w1, z4_1);
                                    z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p5[ic]), w1, z5_1);

                                    k0_ic_ptr += 16;
                                    k1_ic_ptr += 16;
                                }

                                k0_tap_ptr += tap_stride;
                                k1_tap_ptr += tap_stride;
                            }
                        }
                        k0_row_ptr += 3 * tap_stride;
                        k1_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k0_ch_ptr += k_ch_block_stride;
                    k1_ch_ptr += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile0_ptr + 0 * pixel_stride, z0_0);
                _mm512_store_ps(out_tile1_ptr + 0 * pixel_stride, z0_1);

                _mm512_store_ps(out_tile0_ptr + 1 * pixel_stride, z1_0);
                _mm512_store_ps(out_tile1_ptr + 1 * pixel_stride, z1_1);

                _mm512_store_ps(out_tile0_ptr + 2 * pixel_stride, z2_0);
                _mm512_store_ps(out_tile1_ptr + 2 * pixel_stride, z2_1);

                _mm512_store_ps(out_tile0_ptr + 3 * pixel_stride, z3_0);
                _mm512_store_ps(out_tile1_ptr + 3 * pixel_stride, z3_1);

                _mm512_store_ps(out_tile0_ptr + 4 * pixel_stride, z4_0);
                _mm512_store_ps(out_tile1_ptr + 4 * pixel_stride, z4_1);

                _mm512_store_ps(out_tile0_ptr + 5 * pixel_stride, z5_0);
                _mm512_store_ps(out_tile1_ptr + 5 * pixel_stride, z5_1);

                out_tile0_ptr += 6 * pixel_stride;
                out_tile1_ptr += 6 * pixel_stride;
            }

            // 2. PIPELINED YOLO TAIL HANDLING (Remainder is strictly 2 or 4)
            if (w_left == 4) {
                __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
                __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();
                __m512 z2_0 = _mm512_setzero_ps(), z2_1 = _mm512_setzero_ps();
                __m512 z3_0 = _mm512_setzero_ps(), z3_1 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k0_ch_ptr = kernel + ob * k_ob_stride;
                const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k0_row_ptr = k0_ch_ptr;
                    const float* k1_row_ptr = k1_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + (kh - 1);

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw3 = iw_base + 3 * stride + (kw - 1);
                                bool iw3_valid = (iw3 < W);
                                int safe_iw3  = iw3_valid ? iw3 : 0;
                                __mmask16 m3  = iw3_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (size_t)(iw_base + 0 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p1 = in_row_ptr + (size_t)(iw_base + 1 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (size_t)(iw_base + 2 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p3 = in_row_ptr + (size_t)safe_iw3 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma GCC unroll 16
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);
                                    z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);
                                    z3_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w0, z3_0, m3);

                                    z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                                    z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1);
                                    z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w1, z2_1);
                                    z3_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w1, z3_1, m3);

                                    k0_ic_ptr += 16;
                                    k1_ic_ptr += 16;
                                }

                                k0_tap_ptr += tap_stride;
                                k1_tap_ptr += tap_stride;
                            }
                        }
                        k0_row_ptr += 3 * tap_stride;
                        k1_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k0_ch_ptr += k_ch_block_stride;
                    k1_ch_ptr += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile0_ptr + 0 * pixel_stride, z0_0);
                _mm512_store_ps(out_tile1_ptr + 0 * pixel_stride, z0_1);

                _mm512_store_ps(out_tile0_ptr + 1 * pixel_stride, z1_0);
                _mm512_store_ps(out_tile1_ptr + 1 * pixel_stride, z1_1);

                _mm512_store_ps(out_tile0_ptr + 2 * pixel_stride, z2_0);
                _mm512_store_ps(out_tile1_ptr + 2 * pixel_stride, z2_1);

                _mm512_store_ps(out_tile0_ptr + 3 * pixel_stride, z3_0);
                _mm512_store_ps(out_tile1_ptr + 3 * pixel_stride, z3_1);

            } else if (w_left == 2) {
                __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
                __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k0_ch_ptr = kernel + ob * k_ob_stride;
                const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k0_row_ptr = k0_ch_ptr;
                    const float* k1_row_ptr = k1_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + (kh - 1);

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw1 = iw_base + 1 * stride + (kw - 1);
                                bool iw1_valid = (iw1 < W);
                                int safe_iw1  = iw1_valid ? iw1 : 0;
                                __mmask16 m1  = iw1_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (size_t)(iw_base + 0 * stride + (kw - 1)) * pixel_stride;
                                const float* in_p1 = in_row_ptr + (size_t)safe_iw1 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma GCC unroll 16
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z1_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0, m1);

                                    z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                                    z1_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1, m1);

                                    k0_ic_ptr += 16;
                                    k1_ic_ptr += 16;
                                }

                                k0_tap_ptr += tap_stride;
                                k1_tap_ptr += tap_stride;
                            }
                        }
                        k0_row_ptr += 3 * tap_stride;
                        k1_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k0_ch_ptr += k_ch_block_stride;
                    k1_ch_ptr += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile0_ptr + 0 * pixel_stride, z0_0);
                _mm512_store_ps(out_tile1_ptr + 0 * pixel_stride, z0_1);

                _mm512_store_ps(out_tile0_ptr + 1 * pixel_stride, z1_0);
                _mm512_store_ps(out_tile1_ptr + 1 * pixel_stride, z1_1);
            }

            out_row0_ptr += (size_t)out_W * pixel_stride;
            out_row1_ptr += (size_t)out_W * pixel_stride;
        }

        out_ob0_ptr += 2 * out_plane_stride;
    }
}

#endif
#endif
