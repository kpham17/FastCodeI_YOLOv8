#include <immintrin.h>
#include <stdlib.h>
#include <stdbool.h>

// Requirements:
// 1. input, output, and kernel pointers MUST be 64-byte aligned
// 2. Input Layout:  [C_in / 16, H * W, 16]
// 3. Output Layout: [C_out / 16, H * W, 16]
// 4. Kernel Layout: [C_out / 16, C_in / 16, 16_in, 16_out]

void conv_1x1_chwc_yolo_flat(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    float* __restrict__ output
) {
    const int spatial_dim = H * W;
    const int in_blocks   = input_C >> 4;   // C_in / 16
    const int out_blocks  = output_C >> 4;  // C_out / 16

    const int pixel_stride      = 16;
    const int k_ch_block_stride = 256; // 16_in x 16_out weights
    const int spatial_stride    = spatial_dim * 16;

    float* out_ob_ptr = output;

    for (int ob = 0; ob < out_blocks; ++ob) {
        int s = 0;
        float* out_tile_ptr = out_ob_ptr;

        // 1. MAIN TILE LOOP: 6 spatial pixels concurrently (6400, 1600, or 400 pixels)
        for (; s <= spatial_dim - 6; s += 6) {
            __m512 z0 = _mm512_setzero_ps();
            __m512 z1 = _mm512_setzero_ps();
            __m512 z2 = _mm512_setzero_ps();
            __m512 z3 = _mm512_setzero_ps();
            __m512 z4 = _mm512_setzero_ps();
            __m512 z5 = _mm512_setzero_ps();

            const float* in_ch_ptr = input + s * pixel_stride;
            const float* k_ch_ptr  = kernel + ob * (in_blocks * k_ch_block_stride);

            for (int ib = 0; ib < in_blocks; ++ib) {
                // Vector loads for 6 contiguous spatial locations
                __m512 in0 = _mm512_load_ps(in_ch_ptr + 0 * pixel_stride);
                __m512 in1 = _mm512_load_ps(in_ch_ptr + 1 * pixel_stride);
                __m512 in2 = _mm512_load_ps(in_ch_ptr + 2 * pixel_stride);
                __m512 in3 = _mm512_load_ps(in_ch_ptr + 3 * pixel_stride);
                __m512 in4 = _mm512_load_ps(in_ch_ptr + 4 * pixel_stride);
                __m512 in5 = _mm512_load_ps(in_ch_ptr + 5 * pixel_stride);

                const float* k_ic_ptr = k_ch_ptr;

                #pragma unroll(16)
                for (int ic = 0; ic < 16; ++ic) {
                    __m512 w = _mm512_load_ps(k_ic_ptr);

                    __m512 v0 = _mm512_set1_ps(((float*)&in0)[ic]);
                    __m512 v1 = _mm512_set1_ps(((float*)&in1)[ic]);
                    __m512 v2 = _mm512_set1_ps(((float*)&in2)[ic]);
                    __m512 v3 = _mm512_set1_ps(((float*)&in3)[ic]);
                    __m512 v4 = _mm512_set1_ps(((float*)&in4)[ic]);
                    __m512 v5 = _mm512_set1_ps(((float*)&in5)[ic]);

                    // Interleaved FMAs across 6 registers (hides 4-cycle FMA latency)
                    z0 = _mm512_fmadd_ps(v0, w, z0);
                    z1 = _mm512_fmadd_ps(v1, w, z1);
                    z2 = _mm512_fmadd_ps(v2, w, z2);
                    z3 = _mm512_fmadd_ps(v3, w, z3);
                    z4 = _mm512_fmadd_ps(v4, w, z4);
                    z5 = _mm512_fmadd_ps(v5, w, z5);

                    k_ic_ptr += 16;
                }

                in_ch_ptr += spatial_stride;
                k_ch_ptr  += k_ch_block_stride;
            }

            // Continuous 64-byte aligned stores
            _mm512_store_ps(out_tile_ptr + 0 * pixel_stride, z0);
            _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
            _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
            _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);
            _mm512_store_ps(out_tile_ptr + 4 * pixel_stride, z4);
            _mm512_store_ps(out_tile_ptr + 5 * pixel_stride, z5);

            out_tile_ptr += 6 * pixel_stride;
        }

        // 2. FIXED TAIL: (Always executes exactly 4 remaining pixels for YOLO)
        __m512 z0 = _mm512_setzero_ps();
        __m512 z1 = _mm512_setzero_ps();
        __m512 z2 = _mm512_setzero_ps();
        __m512 z3 = _mm512_setzero_ps();

        const float* in_ch_ptr = input + s * pixel_stride;
        const float* k_ch_ptr  = kernel + ob * (in_blocks * k_ch_block_stride);

        for (int ib = 0; ib < in_blocks; ++ib) {
            __m512 in0 = _mm512_load_ps(in_ch_ptr + 0 * pixel_stride);
            __m512 in1 = _mm512_load_ps(in_ch_ptr + 1 * pixel_stride);
            __m512 in2 = _mm512_load_ps(in_ch_ptr + 2 * pixel_stride);
            __m512 in3 = _mm512_load_ps(in_ch_ptr + 3 * pixel_stride);

            const float* k_ic_ptr = k_ch_ptr;

            #pragma unroll(16)
            for (int ic = 0; ic < 16; ++ic) {
                __m512 w = _mm512_load_ps(k_ic_ptr);

                __m512 v0 = _mm512_set1_ps(((float*)&in0)[ic]);
                __m512 v1 = _mm512_set1_ps(((float*)&in1)[ic]);
                __m512 v2 = _mm512_set1_ps(((float*)&in2)[ic]);
                __m512 v3 = _mm512_set1_ps(((float*)&in3)[ic]);

                z0 = _mm512_fmadd_ps(v0, w, z0);
                z1 = _mm512_fmadd_ps(v1, w, z1);
                z2 = _mm512_fmadd_ps(v2, w, z2);
                z3 = _mm512_fmadd_ps(v3, w, z3);

                k_ic_ptr += 16;
            }

            in_ch_ptr += spatial_stride;
            k_ch_ptr  += k_ch_block_stride;
        }

        _mm512_store_ps(out_tile_ptr + 0 * pixel_stride, z0);
        _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
        _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
        _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);

        out_ob_ptr += spatial_stride;
    }
}

void conv_3x3_chwc_yolo_tail(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride,
    float* __restrict__ output
) {
    int in_blocks  = input_C >> 4;   // C_in / 16
    int out_blocks = output_C >> 4;  // C_out / 16

    int out_H = (H - 1) / stride + 1;
    int out_W = (W - 1) / stride + 1;

    // Stride constants (in float units)
    const int spatial_plane_stride = H * W * 16;
    const int row_stride           = W * 16;
    const int pixel_stride         = 16;
    const int tap_stride           = 256;
    const int k_ch_block_stride    = 9 * 256;
    const int out_plane_stride     = out_H * out_W * 16;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    // Pre-calculate remainder (YOLO guarantees w_left is either 2 or 4)
    int w_left = out_W % 6;

    float* out_ob_ptr = output;

    for (int ob = 0; ob < out_blocks; ++ob) {
        float* out_row_ptr = out_ob_ptr;

        for (int oh = 0; oh < out_H; ++oh) {
            int ow = 0;
            int ih_base = oh * stride;
            float* out_tile_ptr = out_row_ptr;

            // 1. MAIN TILE LOOP (6 pixels at a time)
            for (; ow <= out_W - 6; ow += 6) {
                __m512 z0 = _mm512_setzero_ps();
                __m512 z1 = _mm512_setzero_ps();
                __m512 z2 = _mm512_setzero_ps();
                __m512 z3 = _mm512_setzero_ps();
                __m512 z4 = _mm512_setzero_ps();
                __m512 z5 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k_ch_ptr  = kernel + ob * (in_blocks * k_ch_block_stride);

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k_row_ptr = k_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k_tap_ptr  = k_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + kw - 1;

                                bool iw0_valid = (iw0 >= 0);
                                int safe_iw0  = iw0_valid ? iw0 : 0;
                                __mmask16 m0  = iw0_valid ? mask_all : mask_zero;

                                int iw1 = iw_base + 1 * stride + kw - 1;
                                int iw2 = iw_base + 2 * stride + kw - 1;
                                int iw3 = iw_base + 3 * stride + kw - 1;
                                int iw4 = iw_base + 4 * stride + kw - 1;
                                int iw5 = iw_base + 5 * stride + kw - 1;

                                const float* in_base = in_row_ptr;

                                __m512 in0 = _mm512_load_ps(in_base + safe_iw0 * pixel_stride);
                                __m512 in1 = _mm512_load_ps(in_base + iw1 * pixel_stride);
                                __m512 in2 = _mm512_load_ps(in_base + iw2 * pixel_stride);
                                __m512 in3 = _mm512_load_ps(in_base + iw3 * pixel_stride);
                                __m512 in4 = _mm512_load_ps(in_base + iw4 * pixel_stride);
                                __m512 in5 = _mm512_load_ps(in_base + iw5 * pixel_stride);

                                const float* k_ic_ptr = k_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w = _mm512_load_ps(k_ic_ptr);

                                    __m512 v0 = _mm512_set1_ps(((float*)&in0)[ic]);
                                    __m512 v1 = _mm512_set1_ps(((float*)&in1)[ic]);
                                    __m512 v2 = _mm512_set1_ps(((float*)&in2)[ic]);
                                    __m512 v3 = _mm512_set1_ps(((float*)&in3)[ic]);
                                    __m512 v4 = _mm512_set1_ps(((float*)&in4)[ic]);
                                    __m512 v5 = _mm512_set1_ps(((float*)&in5)[ic]);

                                    z0 = _mm512_mask_fmadd_ps(v0, m0, w, z0);
                                    z1 = _mm512_fmadd_ps(v1, w, z1);
                                    z2 = _mm512_fmadd_ps(v2, w, z2);
                                    z3 = _mm512_fmadd_ps(v3, w, z3);
                                    z4 = _mm512_fmadd_ps(v4, w, z4);
                                    z5 = _mm512_fmadd_ps(v5, w, z5);

                                    k_ic_ptr += 16;
                                }

                                k_tap_ptr += tap_stride;
                            }
                        } else {
                            k_row_ptr += 3 * tap_stride;
                            continue;
                        }
                        k_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k_ch_ptr  += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile_ptr + 0 * pixel_stride, z0);
                _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
                _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
                _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);
                _mm512_store_ps(out_tile_ptr + 4 * pixel_stride, z4);
                _mm512_store_ps(out_tile_ptr + 5 * pixel_stride, z5);

                out_tile_ptr += 6 * pixel_stride;
            }

            // 2. PIPELINED YOLO TAIL HANDLING (Remainder is strictly 2 or 4)
            if (w_left == 4) {
                __m512 z0 = _mm512_setzero_ps();
                __m512 z1 = _mm512_setzero_ps();
                __m512 z2 = _mm512_setzero_ps();
                __m512 z3 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k_ch_ptr  = kernel + ob * (in_blocks * k_ch_block_stride);

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k_row_ptr = k_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k_tap_ptr  = k_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + kw - 1;
                                int iw1 = iw_base + 1 * stride + kw - 1;
                                int iw2 = iw_base + 2 * stride + kw - 1;
                                int iw3 = iw_base + 3 * stride + kw - 1; // Can hit right pad (iw3 == W)

                                bool iw3_valid = (iw3 < W);
                                int safe_iw3  = iw3_valid ? iw3 : 0;
                                __mmask16 m3  = iw3_valid ? mask_all : mask_zero;

                                const float* in_base = in_row_ptr;

                                __m512 in0 = _mm512_load_ps(in_base + iw0 * pixel_stride);
                                __m512 in1 = _mm512_load_ps(in_base + iw1 * pixel_stride);
                                __m512 in2 = _mm512_load_ps(in_base + iw2 * pixel_stride);
                                __m512 in3 = _mm512_load_ps(in_base + safe_iw3 * pixel_stride);

                                const float* k_ic_ptr = k_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w = _mm512_load_ps(k_ic_ptr);

                                    __m512 v0 = _mm512_set1_ps(((float*)&in0)[ic]);
                                    __m512 v1 = _mm512_set1_ps(((float*)&in1)[ic]);
                                    __m512 v2 = _mm512_set1_ps(((float*)&in2)[ic]);
                                    __m512 v3 = _mm512_set1_ps(((float*)&in3)[ic]);

                                    z0 = _mm512_fmadd_ps(v0, w, z0);
                                    z1 = _mm512_fmadd_ps(v1, w, z1);
                                    z2 = _mm512_fmadd_ps(v2, w, z2);
                                    z3 = _mm512_mask_fmadd_ps(v3, m3, w, z3); // Mask rightmost pad

                                    k_ic_ptr += 16;
                                }

                                k_tap_ptr += tap_stride;
                            }
                        } else {
                            k_row_ptr += 3 * tap_stride;
                            continue;
                        }
                        k_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k_ch_ptr  += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile_ptr + 0 * pixel_stride, z0);
                _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
                _mm512_store_ps(out_tile_ptr + 2 * pixel_stride, z2);
                _mm512_store_ps(out_tile_ptr + 3 * pixel_stride, z3);

            } else if (w_left == 2) {
                __m512 z0 = _mm512_setzero_ps();
                __m512 z1 = _mm512_setzero_ps();

                int iw_base = ow * stride;

                const float* in_ch_ptr = input;
                const float* k_ch_ptr  = kernel + ob * (in_blocks * k_ch_block_stride);

                for (int ib = 0; ib < in_blocks; ++ib) {
                    const float* k_row_ptr = k_ch_ptr;

                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k_tap_ptr  = k_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + kw - 1;
                                int iw1 = iw_base + 1 * stride + kw - 1; // Can hit right pad (iw1 == W)

                                bool iw1_valid = (iw1 < W);
                                int safe_iw1  = iw1_valid ? iw1 : 0;
                                __mmask16 m1  = iw1_valid ? mask_all : mask_zero;

                                const float* in_base = in_row_ptr;

                                __m512 in0 = _mm512_load_ps(in_base + iw0 * pixel_stride);
                                __m512 in1 = _mm512_load_ps(in_base + safe_iw1 * pixel_stride);

                                const float* k_ic_ptr = k_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w = _mm512_load_ps(k_ic_ptr);

                                    __m512 v0 = _mm512_set1_ps(((float*)&in0)[ic]);
                                    __m512 v1 = _mm512_set1_ps(((float*)&in1)[ic]);

                                    z0 = _mm512_fmadd_ps(v0, w, z0);
                                    z1 = _mm512_mask_fmadd_ps(v1, m1, w, z1); // Mask rightmost pad

                                    k_ic_ptr += 16;
                                }

                                k_tap_ptr += tap_stride;
                            }
                        } else {
                            k_row_ptr += 3 * tap_stride;
                            continue;
                        }
                        k_row_ptr += 3 * tap_stride;
                    }

                    in_ch_ptr += spatial_plane_stride;
                    k_ch_ptr  += k_ch_block_stride;
                }

                _mm512_store_ps(out_tile_ptr + 0 * pixel_stride, z0);
                _mm512_store_ps(out_tile_ptr + 1 * pixel_stride, z1);
            }

            out_row_ptr += out_W * pixel_stride;
        }

        out_ob_ptr += out_plane_stride;
    }
}