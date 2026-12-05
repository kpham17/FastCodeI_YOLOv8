#include <immintrin.h>
#include <stdbool.h>
#include <omp.h>

static inline __attribute__((always_inline)) void conv_1x1_tile_pass(
    const float* __restrict__ input,
    int spatial_plane_stride,
    const float* __restrict__ k0_ob_base,
    const float* __restrict__ k1_ob_base,
    float* __restrict__ out_ob0_strip,
    float* __restrict__ out_ob1_strip,
    int p_strip_start,
    int p_strip_end,
    int ib_start,
    int ib_end,
    const bool is_first_ib_block // compile-time constant -> zero runtime branches
) {
    const int k_ch_block_stride = 256; // 1x1x16x16
    const bool has_tail4 = ((p_strip_end - p_strip_start) % 6) != 0;

    int p = p_strip_start;
    float* out_tile0_ptr = out_ob0_strip;
    float* out_tile1_ptr = out_ob1_strip;

    // 1. MAIN TILE LOOP: 6 pixels x 32 channels (100% unmasked, zero branches)
    for (; p <= p_strip_end - 6; p += 6) {
        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);
        __m512 z4_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 64);
        __m512 z5_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 80);

        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);
        __m512 z4_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 64);
        __m512 z5_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 80);

        const float* in_ib_ptr = input + ib_start * spatial_plane_stride + p * 16;
        const float* k0_ib_ptr = k0_ob_base + ib_start * k_ch_block_stride;
        const float* k1_ib_ptr = k1_ob_base + ib_start * k_ch_block_stride;

        for (int ib = ib_start; ib < ib_end; ++ib) {
            const float* k0_ptr = k0_ib_ptr;
            const float* k1_ptr = k1_ib_ptr;

            #pragma unroll(4)
            for (int ic = 0; ic < 16; ++ic) {
                __m512 w = _mm512_load_ps(k0_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic]),      w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 16]), w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 32]), w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 48]), w, z3_0);
                z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 64]), w, z4_0);
                z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 80]), w, z5_0);

                w = _mm512_load_ps(k1_ptr);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic]),      w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 16]), w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 32]), w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 48]), w, z3_1);
                z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 64]), w, z4_1);
                z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 80]), w, z5_1);

                k0_ptr += 16;
                k1_ptr += 16;
            }

            in_ib_ptr += spatial_plane_stride;
            k0_ib_ptr += k_ch_block_stride;
            k1_ib_ptr += k_ch_block_stride;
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

    // 2. FINAL STRIP TAIL: Guaranteed 4 pixels (N % 6 == 4)
    if (has_tail4) {
        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);

        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);

        const float* in_ib_ptr = input + ib_start * spatial_plane_stride + p * 16;
        const float* k0_ib_ptr = k0_ob_base + ib_start * k_ch_block_stride;
        const float* k1_ib_ptr = k1_ob_base + ib_start * k_ch_block_stride;

        for (int ib = ib_start; ib < ib_end; ++ib) {
            const float* k0_ptr = k0_ib_ptr;
            const float* k1_ptr = k1_ib_ptr;

            #pragma unroll(4)
            for (int ic = 0; ic < 16; ++ic) {
                __m512 w = _mm512_load_ps(k0_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic]),      w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 16]), w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 32]), w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 48]), w, z3_0);

                w = _mm512_load_ps(k1_ptr);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic]),      w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 16]), w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 32]), w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib_ptr[ic + 48]), w, z3_1);

                k0_ptr += 16;
                k1_ptr += 16;
            }

            in_ib_ptr += spatial_plane_stride;
            k0_ib_ptr += k_ch_block_stride;
            k1_ib_ptr += k_ch_block_stride;
        }

        _mm512_store_ps(out_tile0_ptr,      z0_0);
        _mm512_store_ps(out_tile0_ptr + 16, z1_0);
        _mm512_store_ps(out_tile0_ptr + 32, z2_0);
        _mm512_store_ps(out_tile0_ptr + 48, z3_0);

        _mm512_store_ps(out_tile1_ptr,      z0_1);
        _mm512_store_ps(out_tile1_ptr + 16, z1_1);
        _mm512_store_ps(out_tile1_ptr + 32, z2_1);
        _mm512_store_ps(out_tile1_ptr + 48, z3_1);
    }
}

void conv_1x1_stride1_chwc_yolov8l_flat_6x32_omp(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    float* __restrict__ output,
    int num_threads // pass <= 0 to use OMP_NUM_THREADS / runtime default
) {
    const int in_blocks  = input_C >> 4;
    const int out_blocks = output_C >> 4;
    const int ob_pairs   = out_blocks >> 1;

    const int N                    = H * W;       // Square YOLO feature map: N % 6 == 4 always
    const int spatial_plane_stride = N * 16;
    const int k_ob_stride          = in_blocks * 256;

    // Whole-way L1D budget (8 ways = 32 KB):
    // 4 ways (16 KB) weights (ib_tile=8) + 3 ways (12 KB) input (p_strip=24) + 1 way output/stack
    const int ib_tile     = 8;
    const int p_strip     = 24;
    const int num_strips  = (N + p_strip - 1) / p_strip;
    const int total_tasks = ob_pairs * num_strips;

    #pragma omp parallel num_threads(num_threads > 0 ? num_threads : omp_get_max_threads())
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        const int base_chunk = total_tasks / nthreads;
        const int remainder  = total_tasks % nthreads;
        const int task_start = tid * base_chunk + (tid < remainder ? tid : remainder);
        const int task_end   = task_start + base_chunk + (tid < remainder ? 1 : 0);

        for (int task = task_start; task < task_end; ++task) {
            const int obp       = task / num_strips;
            const int strip_idx = task % num_strips;

            const int ob = obp << 1;
            const int p_strip_start = strip_idx * p_strip;
            int p_strip_end = p_strip_start + p_strip;
            if (p_strip_end > N) p_strip_end = N;

            float* const out_ob0_strip = output + ob * spatial_plane_stride + p_strip_start * 16;
            float* const out_ob1_strip = out_ob0_strip + spatial_plane_stride;

            const float* const k0_ob_base = kernel + ob * k_ob_stride;
            const float* const k1_ob_base = k0_ob_base + k_ob_stride;

            // First ib tile [0, min(8, in_blocks)): compile-time constant true -> pure vxorps
            const int first_ib_end = (ib_tile < in_blocks) ? ib_tile : in_blocks;
            conv_1x1_tile_pass(
                input, spatial_plane_stride,
                k0_ob_base, k1_ob_base,
                out_ob0_strip, out_ob1_strip,
                p_strip_start, p_strip_end,
                0, first_ib_end, true
            );

            // Remaining ib tiles: compile-time constant false -> pure vmovaps loads
            for (int ib_start = ib_tile; ib_start < in_blocks; ib_start += ib_tile) {
                const int ib_end = (ib_start + ib_tile < in_blocks) ? (ib_start + ib_tile) : in_blocks;
                conv_1x1_tile_pass(
                    input, spatial_plane_stride,
                    k0_ob_base, k1_ob_base,
                    out_ob0_strip, out_ob1_strip,
                    p_strip_start, p_strip_end,
                    ib_start, ib_end, false
                );
            }
        }
    }
}


#include <immintrin.h>
#include <stdbool.h>
#include <omp.h>

static inline __attribute__((always_inline)) void conv_3x3_strip_pass(
    const float* __restrict__ in_ch_ptr,
    int H, int W, int row_stride,
    const float* __restrict__ k0_ib_base,
    const float* __restrict__ k1_ib_base,
    float* __restrict__ out_ob0_strip,
    float* __restrict__ out_ob1_strip,
    int out_H, int out_row_stride,
    int ow_strip_start, int ow_strip_end,
    const int stride,            // compile-time constant: 1 or 2
    const bool is_first_ib,      // compile-time constant: true (ib == 0) or false (ib >= 1)
    const bool has_left_border   // compile-time constant: true (strip_idx == 0) or false (strip_idx > 0)
) {
    const int strip_rem = (ow_strip_end - ow_strip_start) % 6;

    // Folds into immediate addressing offsets when stride is a compile-time constant
    const int step1 = stride * 16;
    const int step2 = stride * 32;
    const int step3 = stride * 48;
    const int step4 = stride * 64;
    const int step5 = stride * 80;

    const __mmask16 mask_all  = 0xFFFF;
    const __mmask16 mask_zero = 0x0000;

    float* out_row0_ptr = out_ob0_strip;
    float* out_row1_ptr = out_ob1_strip;

    for (int oh = 0; oh < out_H; ++oh) {
        int ow = ow_strip_start;
        const int ih_base = oh * stride;
        float* out_tile0_ptr = out_row0_ptr;
        float* out_tile1_ptr = out_row1_ptr;

        // 1. MAIN TILE LOOP: 6 pixels x 32 channels
        for (; ow <= ow_strip_end - 6; ow += 6) {
            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
            __m512 z2_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
            __m512 z3_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);
            __m512 z4_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 64);
            __m512 z5_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 80);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
            __m512 z2_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
            __m512 z3_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);
            __m512 z4_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 64);
            __m512 z5_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 80);

            const int iw_base = ow * stride;
            const float* k0_tap_ptr = k0_ib_base;
            const float* k1_tap_ptr = k1_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                    const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw) {
                        if (has_left_border) {
                            const int iw0 = iw_base + kw - 1;
                            const bool iw0_valid = (iw0 >= 0);
                            const __mmask16 m0 = iw0_valid ? mask_all : mask_zero;
                            const float* in_p0 = iw0_valid ? in_p_mid : in_row_ptr;

                            #pragma unroll(4)
                            for (int ic = 0; ic < 16; ++ic) {
                                __m512 w = _mm512_load_ps(k0_tap_ptr);
                                z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_0, m0);
                                z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_0);
                                z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_0);
                                z3_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_0);
                                z4_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_0);
                                z5_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step5]), w, z5_0);

                                w = _mm512_load_ps(k1_tap_ptr);
                                z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[ic]),          w, z0_1, m0);
                                z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_1);
                                z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_1);
                                z3_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_1);
                                z4_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_1);
                                z5_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step5]), w, z5_1);

                                k0_tap_ptr += 16;
                                k1_tap_ptr += 16;
                            }
                        } else {
                            // strip_idx > 0: 100% unmasked FMAs across all 6 pixels
                            #pragma unroll(4)
                            for (int ic = 0; ic < 16; ++ic) {
                                __m512 w = _mm512_load_ps(k0_tap_ptr);
                                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic]),         w, z0_0);
                                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_0);
                                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_0);
                                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_0);
                                z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_0);
                                z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step5]), w, z5_0);

                                w = _mm512_load_ps(k1_tap_ptr);
                                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic]),         w, z0_1);
                                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_1);
                                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_1);
                                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step3]), w, z3_1);
                                z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step4]), w, z4_1);
                                z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p_mid[ic + step5]), w, z5_1);

                                k0_tap_ptr += 16;
                                k1_tap_ptr += 16;
                            }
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

        // 2. STRIP TAIL HANDLING: strip_rem == 4 (starts at ow >= 6 -> iw0 >= 5, never left-padded)
        if (strip_rem == 4) {
            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);
            __m512 z2_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 32);
            __m512 z3_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 48);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);
            __m512 z2_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 32);
            __m512 z3_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 48);

            const int iw_base = ow * stride;
            const float* k0_tap_ptr = k0_ib_base;
            const float* k1_tap_ptr = k1_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                    const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw3 = iw_base + kw - 1 + 3 * stride;
                        const bool iw3_valid = (iw3 < W);
                        const __mmask16 m3 = iw3_valid ? mask_all : mask_zero;
                        const float* in_p3 = iw3_valid ? (in_p_mid + step3) : in_row_ptr;

                        #pragma unroll(4)
                        for (int ic = 0; ic < 16; ++ic) {
                            __m512 w = _mm512_load_ps(k0_tap_ptr);
                            z0_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic]),         w, z0_0);
                            z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_0);
                            z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_0);
                            z3_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]),            w, z3_0, m3);

                            w = _mm512_load_ps(k1_tap_ptr);
                            z0_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic]),         w, z0_1);
                            z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step1]), w, z1_1);
                            z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic + step2]), w, z2_1);
                            z3_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[ic]),            w, z3_1, m3);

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

        // 3. STRIP TAIL HANDLING: strip_rem == 2 (starts at ow >= 6 -> iw0 >= 5, never left-padded)
        } else if (strip_rem == 2) {
            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile0_ptr + 16);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out_tile1_ptr + 16);

            const int iw_base = ow * stride;
            const float* k0_tap_ptr = k0_ib_base;
            const float* k1_tap_ptr = k1_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = ih_base + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_row_ptr = in_ch_ptr + ih * row_stride;
                    const float* in_p_mid   = in_row_ptr + (iw_base - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw1 = iw_base + kw - 1 + stride;
                        const bool iw1_valid = (iw1 < W);
                        const __mmask16 m1 = iw1_valid ? mask_all : mask_zero;
                        const float* in_p1 = iw1_valid ? (in_p_mid + step1) : in_row_ptr;

                        #pragma unroll(4)
                        for (int ic = 0; ic < 16; ++ic) {
                            __m512 w = _mm512_load_ps(k0_tap_ptr);
                            z0_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic]), w, z0_0);
                            z1_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]),    w, z1_0, m1);

                            w = _mm512_load_ps(k1_tap_ptr);
                            z0_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p_mid[ic]), w, z0_1);
                            z1_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[ic]),    w, z1_1, m1);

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

// Helper to dispatch ib = 0 (vxorps) and ib = 1..in_blocks-1 (vmovaps) for a fixed compile-time stride
static inline __attribute__((always_inline)) void conv_3x3_strip(
    const float* __restrict__ input,
    int H, int W, int in_blocks,
    const float* __restrict__ k0_ob_base,
    const float* __restrict__ k1_ob_base,
    float* __restrict__ out_ob0_strip,
    float* __restrict__ out_ob1_strip,
    int out_H, int out_row_stride,
    int ow_strip_start, int ow_strip_end,
    const int stride,           // compile-time constant: 1 or 2
    const bool has_left_border  // compile-time constant: true or false
) {
    const int spatial_plane_stride = H * W * 16;
    const int row_stride           = W * 16;
    const int k_ch_block_stride    = 9 * 256;

    const float* in_ch_ptr  = input;
    const float* k0_ib_base = k0_ob_base;
    const float* k1_ib_base = k1_ob_base;

    // Pass 0 (ib == 0): compile-time constant true -> pure vxorps, zero output loads
    conv_3x3_strip_pass(
        in_ch_ptr, H, W, row_stride,
        k0_ib_base, k1_ib_base,
        out_ob0_strip, out_ob1_strip,
        out_H, out_row_stride,
        ow_strip_start, ow_strip_end,
        stride, true, has_left_border
    );

    // Passes 1 .. in_blocks - 1: compile-time constant false -> pure vmovaps loads
    for (int ib = 1; ib < in_blocks; ++ib) {
        in_ch_ptr  += spatial_plane_stride;
        k0_ib_base += k_ch_block_stride;
        k1_ib_base += k_ch_block_stride;

        conv_3x3_strip_pass(
            in_ch_ptr, H, W, row_stride,
            k0_ib_base, k1_ib_base,
            out_ob0_strip, out_ob1_strip,
            out_H, out_row_stride,
            ow_strip_start, ow_strip_end,
            stride, false, has_left_border
        );
    }
}

void conv_3x3(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel,
    int output_C,
    int stride,
    float* __restrict__ output,
    int num_threads // pass <= 0 to use OMP_NUM_THREADS / runtime default
) {
    const int in_blocks  = input_C >> 4;   // C_in / 16
    const int out_blocks = output_C >> 4;  // C_out / 16 (strictly even)
    const int ob_pairs   = out_blocks >> 1;

    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;

    const int out_row_stride   = out_W * 16;
    const int out_plane_stride = out_H * out_row_stride;
    const int k_ob_stride      = in_blocks * 9 * 256;

    // Whole-way L1D budget (8 ways = 32 KB): 5 ways weights + 2 ways input + 1 way output/stack
    const int w_strip     = (stride == 1) ? 36 : 12;
    const int num_strips  = (out_W + w_strip - 1) / w_strip;
    const int total_tasks = ob_pairs * num_strips;

    #pragma omp parallel num_threads(num_threads > 0 ? num_threads : omp_get_max_threads())
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        // Contiguous block partition across total_tasks = ob_pairs * num_strips
        const int base_chunk = total_tasks / nthreads;
        const int remainder  = total_tasks % nthreads;
        const int task_start = tid * base_chunk + (tid < remainder ? tid : remainder);
        const int task_end   = task_start + base_chunk + (tid < remainder ? 1 : 0);

        for (int task = task_start; task < task_end; ++task) {
            const int obp       = task / num_strips;
            const int strip_idx = task % num_strips;

            const int ob = obp << 1;
            const int ow_strip_start = strip_idx * w_strip;
            int ow_strip_end = ow_strip_start + w_strip;
            if (ow_strip_end > out_W) ow_strip_end = out_W;

            float* const out_ob0_strip = output + ob * out_plane_stride + ow_strip_start * 16;
            float* const out_ob1_strip = out_ob0_strip + out_plane_stride;

            const float* const k0_ob_base = kernel + ob * k_ob_stride;
            const float* const k1_ob_base = k0_ob_base + k_ob_stride;

            // Dispatch compile-time specialized stride (1 vs 2) and border flag (strip_idx == 0 vs > 0)
            if (stride == 1) {
                if (strip_idx == 0) {
                    conv_3x3_strip(
                        input, H, W, in_blocks, k0_ob_base, k1_ob_base,
                        out_ob0_strip, out_ob1_strip, out_H, out_row_stride,
                        ow_strip_start, ow_strip_end, 1, true
                    );
                } else {
                    conv_3x3_strip(
                        input, H, W, in_blocks, k0_ob_base, k1_ob_base,
                        out_ob0_strip, out_ob1_strip, out_H, out_row_stride,
                        ow_strip_start, ow_strip_end, 1, false
                    );
                }
            } else {
                if (strip_idx == 0) {
                    conv_3x3_strip(
                        input, H, W, in_blocks, k0_ob_base, k1_ob_base,
                        out_ob0_strip, out_ob1_strip, out_H, out_row_stride,
                        ow_strip_start, ow_strip_end, 2, true
                    );
                } else {
                    conv_3x3_strip(
                        input, H, W, in_blocks, k0_ob_base, k1_ob_base,
                        out_ob0_strip, out_ob1_strip, out_H, out_row_stride,
                        ow_strip_start, ow_strip_end, 2, false
                    );
                }
            }
        }
    }
}