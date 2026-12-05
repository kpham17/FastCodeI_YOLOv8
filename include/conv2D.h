#include <immintrin.h>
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
    const int in_blocks  = input_C >> 4;   // C_in / 16
    const int out_blocks = output_C >> 4;  // C_out / 16 (strictly even)

    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;

    // Constant strides (in floats)
    const int spatial_plane_stride = H * W * 16;
    const int row_stride           = W * 16;
    const int out_row_stride       = out_W * 16;
    const int out_plane_stride     = out_H * out_row_stride;
    const int k_ch_block_stride    = 9 * 256;
    const int k_ob_stride          = in_blocks * k_ch_block_stride;

    // Whole-way input budget: 8 ways - 5 ways (18 KB weights) - 1 way (out/stack) = 2 ways (128 lines)
    // stride=1 -> 3 rows * 38 lines = 114 lines (2 ways) -> W_strip = 36
    // stride=2 -> 4 rows * 25 lines = 100 lines (2 ways) -> W_strip = 12
    const int w_strip = (stride == 1) ? 36 : 12;

    // Precomputed SIB pixel offsets
    const int step1 = stride * 16;
    const int step2 = stride * 32;
    const int step3 = stride * 48;
    const int step4 = stride * 64;
    const int step5 = stride * 80;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    float *output = (float *)_mm_malloc(out_H * out_W * output_C * sizeof(float),64);    
    float* out_ob0_base = output;
    

    for (int ob = 0; ob < out_blocks; ob += 2) {
        float* out_ob1_base = out_ob0_base + out_plane_stride;

        const float* in_ch_ptr  = input;
        const float* k0_ib_base = kernel + ob * k_ob_stride;
        const float* k1_ib_base = k0_ib_base + k_ob_stride;

        // Full 3x3 weight pair (18 KB -> 5 rounded-up ways) stays stationary across all strips
        for (int ib = 0; ib < in_blocks; ++ib) {
            const bool first_ib = (ib == 0);

            for (int ow_strip_start = 0; ow_strip_start < out_W; ow_strip_start += w_strip) {
                int ow_strip_end = ow_strip_start + w_strip;
                if (ow_strip_end > out_W) ow_strip_end = out_W;

                const int strip_rem = (ow_strip_end - ow_strip_start) % 6;

                float* out_row0_ptr = out_ob0_base + ow_strip_start * 16;
                float* out_row1_ptr = out_ob1_base + ow_strip_start * 16;

                for (int oh = 0; oh < out_H; ++oh) {
                    int ow = ow_strip_start;
                    const int ih_base = oh * stride;
                    float* out_tile0_ptr = out_row0_ptr;
                    float* out_tile1_ptr = out_row1_ptr;

                    // 1. MAIN TILE LOOP: 6 pixels x 32 channels (14 ZMMs)
                    for (; ow <= ow_strip_end - 6; ow += 6) {
                        __m512 z0_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
                        __m512 z1_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
                        __m512 z2_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
                        __m512 z3_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);
                        __m512 z4_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 64);
                        __m512 z5_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 80);

                        __m512 z0_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
                        __m512 z1_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
                        __m512 z2_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
                        __m512 z3_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);
                        __m512 z4_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 64);
                        __m512 z5_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 80);

                        const int iw_base = ow * stride;
                        const float* k0_tap_ptr = k0_ib_base;
                        const float* k1_tap_ptr = k1_ib_base;

                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = ih_base + kh - 1;

                            if ((unsigned)ih < (unsigned)H) {
                                const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                                const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                                for (int kw = 0; kw < 3; ++kw) {
                                    const int iw0 = iw_base + kw - 1;
                                    const int iw5 = iw0 + 5 * stride;

                                    const bool iw0_valid = (iw0 >= 0);
                                    const bool iw5_valid = (iw5 < W);

                                    const __mmask16 m0 = iw0_valid ? mask_all : mask_zero;
                                    const __mmask16 m5 = iw5_valid ? mask_all : mask_zero;

                                    const float* in_p0 = iw0_valid ? in_p_mid : in_row_ptr;
                                    const float* in_p5 = iw5_valid ? (in_p_mid + step5) : in_row_ptr;

                                    #pragma unroll(4)
                                    for (int ic = 0; ic < 16; ++ic) {
                                        __m512 w = _mm512_load_ps(k0_tap_ptr);
                                        z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_0, m0);
                                        z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_0);
                                        z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_0);
                                        z3_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_0);
                                        z4_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_0);
                                        z5_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p5[ic]),          w, z5_0, m5);

                                        w = _mm512_load_ps(k1_tap_ptr);
                                        z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_1, m0);
                                        z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_1);
                                        z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_1);
                                        z3_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_1);
                                        z4_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_1);
                                        z5_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p5[ic]),          w, z5_1, m5);

                                        k0_tap_ptr += 16;
                                        k1_tap_ptr += 16;
                                    }

                                    in_p_mid += 16;
                                }
                            } else {
                                k0_tap_ptr += 768;
                                k1_tap_ptr += 768;
                            }
                        }

                        _mm512_store_ps(out_tile0_ptr,      z0_0);
                        _mm512_store_ps(out_tile0_ptr + 16, z1_0);
                        _mm512_store_ps(out_tile0_ptr + 32, z2_0);
                        _mm512_store_ps(out_tile0_ptr + 48, z3_0);
                        _mm512_store_ps(out_tile0_ptr + 64, z4_0);
                        _mm512_store_ps(out_tile0_ptr + 80, z5_0);

                        _mm512_store_ps(out_tile1_ptr,      z0_1);
                        _mm512_store_ps(out_tile1_ptr + 16, z1_1);
                        _mm512_store_ps(out_tile1_ptr + 32, z2_1);
                        _mm512_store_ps(out_tile1_ptr + 48, z3_1);
                        _mm512_store_ps(out_tile1_ptr + 64, z4_1);
                        _mm512_store_ps(out_tile1_ptr + 80, z5_1);

                        out_tile0_ptr += 96;
                        out_tile1_ptr += 96;
                    }

                    // 2. STRIP TAIL HANDLING: strip_rem == 4
                    if (strip_rem == 4) {
                        __m512 z0_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
                        __m512 z1_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
                        __m512 z2_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
                        __m512 z3_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);

                        __m512 z0_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
                        __m512 z1_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
                        __m512 z2_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
                        __m512 z3_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);

                        const int iw_base = ow * stride;
                        const float* k0_tap_ptr = k0_ib_base;
                        const float* k1_tap_ptr = k1_ib_base;

                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = ih_base + kh - 1;

                            if ((unsigned)ih < (unsigned)H) {
                                const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                                const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                                for (int kw = 0; kw < 3; ++kw) {
                                    const int iw0 = iw_base + kw - 1;
                                    const int iw3 = iw0 + 3 * stride;

                                    const bool iw0_valid = (iw0 >= 0);
                                    const bool iw3_valid = (iw3 < W);

                                    const __mmask16 m0 = iw0_valid ? mask_all : mask_zero;
                                    const __mmask16 m3 = iw3_valid ? mask_all : mask_zero;

                                    const float* in_p0 = iw0_valid ? in_p_mid : in_row_ptr;
                                    const float* in_p3 = iw3_valid ? (in_p_mid + step3) : in_row_ptr;

                                    #pragma unroll(4)
                                    for (int ic = 0; ic < 16; ++ic) {
                                        __m512 w = _mm512_load_ps(k0_tap_ptr);
                                        z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_0, m0);
                                        z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_0);
                                        z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_0);
                                        z3_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]),          w, z3_0, m3);

                                        w = _mm512_load_ps(k1_tap_ptr);
                                        z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_1, m0);
                                        z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_1);
                                        z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_1);
                                        z3_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]),          w, z3_1, m3);

                                        k0_tap_ptr += 16;
                                        k1_tap_ptr += 16;
                                    }

                                    in_p_mid += 16;
                                }
                            } else {
                                k0_tap_ptr += 768;
                                k1_tap_ptr += 768;
                            }
                        }

                        _mm512_store_ps(out_tile0_ptr,      z0_0);
                        _mm512_store_ps(out_tile0_ptr + 16, z1_0);
                        _mm512_store_ps(out_tile0_ptr + 32, z2_0);
                        _mm512_store_ps(out_tile0_ptr + 48, z3_0);

                        _mm512_store_ps(out_tile1_ptr,      z0_1);
                        _mm512_store_ps(out_tile1_ptr + 16, z1_1);
                        _mm512_store_ps(out_tile1_ptr + 32, z2_1);
                        _mm512_store_ps(out_tile1_ptr + 48, z3_1);

                    // 3. STRIP TAIL HANDLING: strip_rem == 2
                    } else if (strip_rem == 2) {
                        __m512 z0_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
                        __m512 z1_0 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);

                        __m512 z0_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
                        __m512 z1_1 = first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);

                        const int iw_base = ow * stride;
                        const float* k0_tap_ptr = k0_ib_base;
                        const float* k1_tap_ptr = k1_ib_base;

                        for (int kh = 0; kh < 3; ++kh) {
                            const int ih = ih_base + kh - 1;

                            if ((unsigned)ih < (unsigned)H) {
                                const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                                const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                                for (int kw = 0; kw < 3; ++kw) {
                                    const int iw0 = iw_base + kw - 1;
                                    const int iw1 = iw0 + stride;

                                    const bool iw0_valid = (iw0 >= 0);
                                    const bool iw1_valid = (iw1 < W);

                                    const __mmask16 m0 = iw0_valid ? mask_all : mask_zero;
                                    const __mmask16 m1 = iw1_valid ? mask_all : mask_zero;

                                    const float* in_p0 = iw0_valid ? in_p_mid : in_row_ptr;
                                    const float* in_p1 = iw1_valid ? (in_p_mid + step1) : in_row_ptr;

                                    #pragma unroll(4)
                                    for (int ic = 0; ic < 16; ++ic) {
                                        __m512 w = _mm512_load_ps(k0_tap_ptr);
                                        z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_0, m0);
                                        z1_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]),          w, z1_0, m1);

                                        w = _mm512_load_ps(k1_tap_ptr);
                                        z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_1, m0);
                                        z1_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]),          w, z1_1, m1);

                                        k0_tap_ptr += 16;
                                        k1_tap_ptr += 16;
                                    }

                                    in_p_mid += 16;
                                }
                            } else {
                                k0_tap_ptr += 768;
                                k1_tap_ptr += 768;
                            }
                        }

                        _mm512_store_ps(out_tile0_ptr,      z0_0);
                        _mm512_store_ps(out_tile0_ptr + 16, z1_0);

                        _mm512_store_ps(out_tile1_ptr,      z0_1);
                        _mm512_store_ps(out_tile1_ptr + 16, z1_1);
                    }

                    out_row0_ptr += out_row_stride;
                    out_row1_ptr += out_row_stride;
                }
            }

            in_ch_ptr  += spatial_plane_stride;
            k0_ib_base += k_ch_block_stride;
            k1_ib_base += k_ch_block_stride;
        }

        out_ob0_base += 2 * out_plane_stride;
    }

    return output;
}