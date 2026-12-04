#include <immintrin.h>
#include <stdlib.h>
#include <stdbool.h>

// Requirements:
// 1. input, output, and kernel pointers MUST be 64-byte aligned
// 2. output_C MUST be a multiple of 32 (width multiplier = 1.0)
// 3. Input Layout:  [C_in / 16, H * W, 16]
// 4. Output Layout: [C_out / 16, H * W, 16]
// 5. Kernel Layout: [C_out / 16, C_in / 16, 16_in, 16_out]

void conv_1x1_chwc_yolo_flat_6x32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
) {
    const int spatial_dim = H * W;#include <immintrin.h>
#include <stdbool.h>

// Shape is CHWc ( C/16, H, W, 16)
// Will do 6 output pixels and 16 channels at a time

float* conv_1x1(
    float * __restrict__ input,
    int H,
    int W,
    int input_C,
    float * __restrict__ kernel,
    int output_C
) {   
    const int spatial_dim = H * W;
    const int in_blocks   = input_C >> 4;   // C_in / 16
    const int out_blocks  = output_C >> 4;  // C_out / 16

    const int pixel_stride      = 16;
    const int k_ch_block_stride = 256; // 16_in x 16_out weights
    const int spatial_stride    = spatial_dim * 16;

    float *output = (float *)_mm_malloc(spatial_dim * output_C * sizeof(float),64);    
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
    return output;

}


float* conv_3x3(
    float * __restrict__ input,    // input tensor (H x W x C_in), 64-byte aligned
    int H,           // input height
    int W,           // input width
    int input_C,     // input channels
    float * __restrict__ kernel,   // kernel weights layout: [output_C / 32, input_C, 32], 64-byte aligned
    int output_C,     // output channels 
    int stride
)
{   
    int in_blocks  = input_C >> 4;   // C_in / 16
    int out_blocks = output_C >> 4;  // C_out / 16 (strictly even)

    int out_H = (H - 1) / stride + 1;
    int out_W = (W - 1) / stride + 1;

    // Stride constants (in float units)
    const int spatial_plane_stride = H * W * 16;
    const int row_stride           = W * 16;
    const int pixel_stride         = 16;
    const int tap_stride           = 256;
    const int k_ch_block_stride    = 9 * 256;
    const int k_ob_stride          = in_blocks * k_ch_block_stride;
    const int out_plane_stride     = out_H * out_W * 16;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    // Pre-calculate remainder (YOLO guarantees w_left is either 2 or 4)
    int w_left = out_W % 6;

    float *output = (float *)_mm_malloc(out_H * out_W * output_C * sizeof(float),64);    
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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + kw - 1;
                                bool iw0_valid = (iw0 >= 0);
                                int safe_iw0  = iw0_valid ? iw0 : 0;
                                __mmask16 m0  = iw0_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + safe_iw0 * pixel_stride;
                                const float* in_p1 = in_row_ptr + (iw_base + 1 * stride + kw - 1) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (iw_base + 2 * stride + kw - 1) * pixel_stride;
                                const float* in_p3 = in_row_ptr + (iw_base + 3 * stride + kw - 1) * pixel_stride;
                                const float* in_p4 = in_row_ptr + (iw_base + 4 * stride + kw - 1) * pixel_stride;
                                const float* in_p5 = in_row_ptr + (iw_base + 5 * stride + kw - 1) * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw3 = iw_base + 3 * stride + kw - 1;
                                bool iw3_valid = (iw3 < W);
                                int safe_iw3  = iw3_valid ? iw3 : 0;
                                __mmask16 m3  = iw3_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (iw_base + 0 * stride + kw - 1) * pixel_stride;
                                const float* in_p1 = in_row_ptr + (iw_base + 1 * stride + kw - 1) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (iw_base + 2 * stride + kw - 1) * pixel_stride;
                                const float* in_p3 = in_row_ptr + safe_iw3 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw1 = iw_base + 1 * stride + kw - 1;
                                bool iw1_valid = (iw1 < W);
                                int safe_iw1  = iw1_valid ? iw1 : 0;
                                __mmask16 m1  = iw1_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (iw_base + 0 * stride + kw - 1) * pixel_stride;
                                const float* in_p1 = in_row_ptr + safe_iw1 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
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

            out_row0_ptr += out_W * pixel_stride;
            out_row1_ptr += out_W * pixel_stride;
        }

        out_ob0_ptr += 2 * out_plane_stride;
    }

    return output;
}
    const int in_blocks   = input_C >> 4;   // C_in / 16
    const int out_blocks  = output_C >> 4;  // C_out / 16 (strictly even)

    const int pixel_stride      = 16;
    const int k_ch_block_stride = 256; // 16_in x 16_out weights
    const int k_ob_stride       = in_blocks * k_ch_block_stride;
    const int spatial_stride    = spatial_dim * 16;

    float *output = (float *)_mm_malloc(spatial_dim * output_C * sizeof(float),64);        
    float* out_ob0_ptr = output;

    for (int ob = 0; ob < out_blocks; ob += 2) {
        int s = 0;
        float* out_tile0_ptr = out_ob0_ptr;
        float* out_tile1_ptr = out_ob0_ptr + spatial_stride;

        // 1. MAIN TILE LOOP: 6 spatial pixels x 32 output channels
        for (; s <= spatial_dim - 6; s += 6) {
            __m512 z0_0 = _mm512_setzero_ps(), z0_1 = _mm512_setzero_ps();
            __m512 z1_0 = _mm512_setzero_ps(), z1_1 = _mm512_setzero_ps();
            __m512 z2_0 = _mm512_setzero_ps(), z2_1 = _mm512_setzero_ps();
            __m512 z3_0 = _mm512_setzero_ps(), z3_1 = _mm512_setzero_ps();
            __m512 z4_0 = _mm512_setzero_ps(), z4_1 = _mm512_setzero_ps();
            __m512 z5_0 = _mm512_setzero_ps(), z5_1 = _mm512_setzero_ps();

            const float* in_ch_ptr = input + s * pixel_stride;
            const float* k0_ch_ptr = kernel + ob * k_ob_stride;
            const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

            for (int ib = 0; ib < in_blocks; ++ib) {
                const float* in_p0 = in_ch_ptr + 0 * pixel_stride;
                const float* in_p1 = in_ch_ptr + 1 * pixel_stride;
                const float* in_p2 = in_ch_ptr + 2 * pixel_stride;
                const float* in_p3 = in_ch_ptr + 3 * pixel_stride;
                const float* in_p4 = in_ch_ptr + 4 * pixel_stride;
                const float* in_p5 = in_ch_ptr + 5 * pixel_stride;

                const float* k0_ic_ptr = k0_ch_ptr;
                const float* k1_ic_ptr = k1_ch_ptr;

                #pragma unroll(16)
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

                in_ch_ptr += spatial_stride;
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

        const float* in_ch_ptr = input + s * pixel_stride;
        const float* k0_ch_ptr = kernel + ob * k_ob_stride;
        const float* k1_ch_ptr = k0_ch_ptr + k_ob_stride;

        for (int ib = 0; ib < in_blocks; ++ib) {
            const float* in_p0 = in_ch_ptr + 0 * pixel_stride;
            const float* in_p1 = in_ch_ptr + 1 * pixel_stride;
            const float* in_p2 = in_ch_ptr + 2 * pixel_stride;
            const float* in_p3 = in_ch_ptr + 3 * pixel_stride;

            const float* k0_ic_ptr = k0_ch_ptr;
            const float* k1_ic_ptr = k1_ch_ptr;

            #pragma unroll(16)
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

            in_ch_ptr += spatial_stride;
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
    return output;
}

float* conv_3x3(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride
) 
{
    int in_blocks  = input_C >> 4;   // C_in / 16
    int out_blocks = output_C >> 4;  // C_out / 16 (strictly even)

    int out_H = (H - 1) / stride + 1;
    int out_W = (W - 1) / stride + 1;

    // Stride constants (in float units)
    const int spatial_plane_stride = H * W * 16;
    const int row_stride           = W * 16;
    const int pixel_stride         = 16;
    const int tap_stride           = 256;
    const int k_ch_block_stride    = 9 * 256;
    const int k_ob_stride          = in_blocks * k_ch_block_stride;
    const int out_plane_stride     = out_H * out_W * 16;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    // Pre-calculate remainder (YOLO guarantees w_left is either 2 or 4)
    int w_left = out_W % 6;

    float *output = (float *)_mm_malloc(out_H * out_W * output_C * sizeof(float),64);    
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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw0 = iw_base + 0 * stride + kw - 1;
                                bool iw0_valid = (iw0 >= 0);
                                int safe_iw0  = iw0_valid ? iw0 : 0;
                                __mmask16 m0  = iw0_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + safe_iw0 * pixel_stride;
                                const float* in_p1 = in_row_ptr + (iw_base + 1 * stride + kw - 1) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (iw_base + 2 * stride + kw - 1) * pixel_stride;
                                const float* in_p3 = in_row_ptr + (iw_base + 3 * stride + kw - 1) * pixel_stride;
                                const float* in_p4 = in_row_ptr + (iw_base + 4 * stride + kw - 1) * pixel_stride;
                                const float* in_p5 = in_row_ptr + (iw_base + 5 * stride + kw - 1) * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p0[ic]), m0, w0, z0_0);
                                    z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);
                                    z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p3[ic]), w0, z3_0);
                                    z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p4[ic]), w0, z4_0);
                                    z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p5[ic]), w0, z5_0);

                                    z0_1 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p0[ic]), m0, w1, z0_1);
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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw3 = iw_base + 3 * stride + kw - 1;
                                bool iw3_valid = (iw3 < W);
                                int safe_iw3  = iw3_valid ? iw3 : 0;
                                __mmask16 m3  = iw3_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (iw_base + 0 * stride + kw - 1) * pixel_stride;
                                const float* in_p1 = in_row_ptr + (iw_base + 1 * stride + kw - 1) * pixel_stride;
                                const float* in_p2 = in_row_ptr + (iw_base + 2 * stride + kw - 1) * pixel_stride;
                                const float* in_p3 = in_row_ptr + safe_iw3 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);
                                    z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w0, z1_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w0, z2_0);
                                    z3_0 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p3[ic]), m3, w0, z3_0);

                                    z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                                    z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p1[ic]), w1, z1_1);
                                    z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p2[ic]), w1, z2_1);
                                    z3_1 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p3[ic]), m3, w1, z3_1);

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
                        int ih = ih_base + kh - 1;

                        if (ih >= 0 && ih < H) {
                            const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                            const float* k0_tap_ptr = k0_row_ptr;
                            const float* k1_tap_ptr = k1_row_ptr;

                            for (int kw = 0; kw < 3; ++kw) {
                                int iw1 = iw_base + 1 * stride + kw - 1;
                                bool iw1_valid = (iw1 < W);
                                int safe_iw1  = iw1_valid ? iw1 : 0;
                                __mmask16 m1  = iw1_valid ? mask_all : mask_zero;

                                const float* in_p0 = in_row_ptr + (iw_base + 0 * stride + kw - 1) * pixel_stride;
                                const float* in_p1 = in_row_ptr + safe_iw1 * pixel_stride;

                                const float* k0_ic_ptr = k0_tap_ptr;
                                const float* k1_ic_ptr = k1_tap_ptr;

                                #pragma unroll(16)
                                for (int ic = 0; ic < 16; ++ic) {
                                    __m512 w0 = _mm512_load_ps(k0_ic_ptr);
                                    z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w0, z0_0);

                                    __m512 w1 = _mm512_load_ps(k1_ic_ptr);
                                    z1_0 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p1[ic]), m1, w0, z1_0);

                                    z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p0[ic]), w1, z0_1);
                                    z1_1 = _mm512_mask_fmadd_ps(_mm512_set1_ps(in_p1[ic]), m1, w1, z1_1);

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

            out_row0_ptr += out_W * pixel_stride;
            out_row1_ptr += out_W * pixel_stride;
        }

        out_ob0_ptr += 2 * out_plane_stride;
    }
    
    return output;
}