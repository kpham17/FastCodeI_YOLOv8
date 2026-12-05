#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stddef.h>
typedef struct {
    __m256 neg_mask;
    __m256 log2e;
    __m256 ln2;
    __m256 c1;
    __m256 c2;
    __m256 c3;
    __m256 c4;
    __m256 c5;
} SiluConsts256;

static inline __attribute__((always_inline)) SiluConsts256 init_silu_consts_256(void) {
    SiluConsts256 sc;
    sc.neg_mask = _mm256_set1_ps(-0.0f);
    sc.log2e    = _mm256_set1_ps(1.4426950408889634f);
    sc.ln2      = _mm256_set1_ps(0.6931471805599453f);
    sc.c1       = _mm256_set1_ps(1.0f);
    sc.c2       = _mm256_set1_ps(0.5f);
    sc.c3       = _mm256_set1_ps(1.0f / 6.0f);
    sc.c4       = _mm256_set1_ps(1.0f / 24.0f);
    sc.c5       = _mm256_set1_ps(1.0f / 120.0f);
    return sc;
}

static inline __attribute__((always_inline)) void avx2_taylor_silu_store_2zmm(
    __m512 v0,
    __m512 v1,
    const SiluConsts256 sc,
    float* __restrict__ dst0,
    float* __restrict__ dst1
) {
    __m256 ymm0 = _mm512_castps512_ps256(v0);
    __m256 ymm1 = _mm512_extractf32x8_ps(v0, 1);
    __m256 ymm2 = _mm512_castps512_ps256(v1);
    __m256 ymm3 = _mm512_extractf32x8_ps(v1, 1);

    __m256 ymm8  = _mm256_xor_ps(ymm0, sc.neg_mask);
    __m256 ymm9  = _mm256_xor_ps(ymm1, sc.neg_mask);
    __m256 ymm10 = _mm256_xor_ps(ymm2, sc.neg_mask);
    __m256 ymm11 = _mm256_xor_ps(ymm3, sc.neg_mask);

    __m256 ymm12 = _mm256_mul_ps(ymm8,  sc.log2e);
    __m256 ymm13 = _mm256_mul_ps(ymm9,  sc.log2e);
    __m256 ymm14 = _mm256_mul_ps(ymm10, sc.log2e);
    __m256 ymm15 = _mm256_mul_ps(ymm11, sc.log2e);

    __m256 ymm4 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm12));
    __m256 ymm5 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm13));
    __m256 ymm6 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm14));
    __m256 ymm7 = _mm256_castsi256_ps(_mm256_cvtps_epi32(ymm15));

    ymm12 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm4));
    ymm13 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm5));
    ymm14 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm6));
    ymm15 = _mm256_cvtepi32_ps(_mm256_castps_si256(ymm7));

    
    const __m256i exp_bias = _mm256_castps_si256(sc.c1);
    ymm4 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_castps_si256(ymm4), 23), exp_bias));
    ymm5 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_castps_si256(ymm5), 23), exp_bias));
    ymm6 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_castps_si256(ymm6), 23), exp_bias));
    ymm7 = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(_mm256_castps_si256(ymm7), 23), exp_bias));

    ymm8  = _mm256_fnmadd_ps(ymm12, sc.ln2, ymm8);
    ymm9  = _mm256_fnmadd_ps(ymm13, sc.ln2, ymm9);
    ymm10 = _mm256_fnmadd_ps(ymm14, sc.ln2, ymm10);
    ymm11 = _mm256_fnmadd_ps(ymm15, sc.ln2, ymm11);

    ymm12 = _mm256_fmadd_ps(ymm8,  sc.c5, sc.c4);
    ymm13 = _mm256_fmadd_ps(ymm9,  sc.c5, sc.c4);
    ymm14 = _mm256_fmadd_ps(ymm10, sc.c5, sc.c4);
    ymm15 = _mm256_fmadd_ps(ymm11, sc.c5, sc.c4);

    ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, sc.c3);
    ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, sc.c3);
    ymm14 = _mm256_fmadd_ps(ymm10, ymm14, sc.c3);
    ymm15 = _mm256_fmadd_ps(ymm11, ymm15, sc.c3);

    ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, sc.c2);
    ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, sc.c2);
    ymm14 = _mm256_fmadd_ps(ymm10, ymm14, sc.c2);
    ymm15 = _mm256_fmadd_ps(ymm11, ymm15, sc.c2);

    ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, sc.c1);
    ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, sc.c1);
    ymm14 = _mm256_fmadd_ps(ymm10, ymm14, sc.c1);
    ymm15 = _mm256_fmadd_ps(ymm11, ymm15, sc.c1);

    ymm12 = _mm256_fmadd_ps(ymm8,  ymm12, sc.c1);
    ymm13 = _mm256_fmadd_ps(ymm9,  ymm13, sc.c1);
    ymm14 = _mm256_fmadd_ps(ymm10, ymm14, sc.c1);
    ymm15 = _mm256_fmadd_ps(ymm11, ymm15, sc.c1);

    ymm12 = _mm256_rcp14_ps(_mm256_fmadd_ps(ymm12, ymm4, sc.c1));
    ymm13 = _mm256_rcp14_ps(_mm256_fmadd_ps(ymm13, ymm5, sc.c1));
    ymm14 = _mm256_rcp14_ps(_mm256_fmadd_ps(ymm14, ymm6, sc.c1));
    ymm15 = _mm256_rcp14_ps(_mm256_fmadd_ps(ymm15, ymm7, sc.c1));

    _mm256_store_ps(dst0,      _mm256_mul_ps(ymm0, ymm12));
    _mm256_store_ps(dst0 + 8,  _mm256_mul_ps(ymm1, ymm13));
    _mm256_store_ps(dst1,      _mm256_mul_ps(ymm2, ymm14));
    _mm256_store_ps(dst1 + 8,  _mm256_mul_ps(ymm3, ymm15));
}

// ============================================================================
// 1. POINTER-STEPPED FUSED 1x1 CONV + BATCHNORM (6x32, Simple [base+disp] AGUs)
// ============================================================================

static inline __attribute__((always_inline)) void conv_1x1_bn_tile_pass_agu(
    const float* __restrict__ in_tile_start,
    ptrdiff_t in_plane_stride,
    ptrdiff_t out_plane_stride,
    int ib_count,
    const float* __restrict__ k_pair_base,
    const float* __restrict__ bn_scale0,
    const float* __restrict__ bn_shift0,
    float* __restrict__ out_ob0_strip,
    int strip_len,
    const bool is_first_ib_block,
    const bool is_last_ib_block
) {
    __m512 scale0, shift0, scale1, shift1;
    if (is_last_ib_block) {
        scale0 = _mm512_load_ps(bn_scale0);
        shift0 = _mm512_load_ps(bn_shift0);
        scale1 = _mm512_load_ps(bn_scale0 + 16);
        shift1 = _mm512_load_ps(bn_shift0 + 16);
    }

    float* out0 = out_ob0_strip;
    float* const out0_main_end = out0 + (strip_len / 6) * 96;
    const float* in_tile = in_tile_start;
    const ptrdiff_t ib_span = (ptrdiff_t)ib_count * in_plane_stride;
    const ptrdiff_t in_next_ib_step = in_plane_stride - 16;

    // 1. MAIN TILE LOOP: 6 pixels x 32 channels
    // Inner loop uses ONLY [in_ib + imm] and [k_ptr + imm] (1-cycle simple AGUs, micro-fused FMAs)
    while (out0 < out0_main_end) {
        float* const out1 = out0 + out_plane_stride;

        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 16);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 32);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 48);
        __m512 z4_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 64);
        __m512 z5_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 80);

        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 16);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 32);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 48);
        __m512 z4_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 64);
        __m512 z5_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 80);

        const float* in_ib = in_tile;
        const float* const in_ib_end = in_tile + ib_span;
        const float* k_ptr = k_pair_base;

        while (in_ib < in_ib_end) {
            const float* const k_ic_end = k_ptr + 512; // 16 * 32 floats
            for (; k_ptr < k_ic_end; k_ptr += 32, in_ib += 1) {
                __m512 w = _mm512_load_ps(k_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[16]), w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[48]), w, z3_0);
                z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]), w, z4_0);
                z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[80]), w, z5_0);

                w = _mm512_load_ps(k_ptr + 16);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[16]), w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[48]), w, z3_1);
                z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]), w, z4_1);
                z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[80]), w, z5_1);
            }
            in_ib += in_next_ib_step;
        }

        if (is_last_ib_block) {
            z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
            z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);
            z2_0 = _mm512_fmadd_ps(z2_0, scale0, shift0);
            z3_0 = _mm512_fmadd_ps(z3_0, scale0, shift0);
            z4_0 = _mm512_fmadd_ps(z4_0, scale0, shift0);
            z5_0 = _mm512_fmadd_ps(z5_0, scale0, shift0);

            z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
            z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
            z2_1 = _mm512_fmadd_ps(z2_1, scale1, shift1);
            z3_1 = _mm512_fmadd_ps(z3_1, scale1, shift1);
            z4_1 = _mm512_fmadd_ps(z4_1, scale1, shift1);
            z5_1 = _mm512_fmadd_ps(z5_1, scale1, shift1);
        }

        _mm512_store_ps(out0,      z0_0);
        _mm512_store_ps(out0 + 16, z1_0);
        _mm512_store_ps(out0 + 32, z2_0);
        _mm512_store_ps(out0 + 48, z3_0);
        _mm512_store_ps(out0 + 64, z4_0);
        _mm512_store_ps(out0 + 80, z5_0);

        _mm512_store_ps(out1,      z0_1);
        _mm512_store_ps(out1 + 16, z1_1);
        _mm512_store_ps(out1 + 32, z2_1);
        _mm512_store_ps(out1 + 48, z3_1);
        _mm512_store_ps(out1 + 64, z4_1);
        _mm512_store_ps(out1 + 80, z5_1);

        out0    += 96;
        in_tile += 96;
    }

    // 2. FINAL STRIP TAIL: Guaranteed 4 pixels when strip_len % 6 != 0
    if ((strip_len % 6) != 0) {
        float* const out1 = out0 + out_plane_stride;

        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 16);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 32);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 48);

        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 16);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 32);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 48);

        const float* in_ib = in_tile;
        const float* const in_ib_end = in_tile + ib_span;
        const float* k_ptr = k_pair_base;

        while (in_ib < in_ib_end) {
            const float* const k_ic_end = k_ptr + 512;
            for (; k_ptr < k_ic_end; k_ptr += 32, in_ib += 1) {
                __m512 w = _mm512_load_ps(k_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[16]), w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[48]), w, z3_0);

                w = _mm512_load_ps(k_ptr + 16);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[16]), w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[48]), w, z3_1);
            }
            in_ib += in_next_ib_step;
        }

        if (is_last_ib_block) {
            z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
            z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);
            z2_0 = _mm512_fmadd_ps(z2_0, scale0, shift0);
            z3_0 = _mm512_fmadd_ps(z3_0, scale0, shift0);

            z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
            z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
            z2_1 = _mm512_fmadd_ps(z2_1, scale1, shift1);
            z3_1 = _mm512_fmadd_ps(z3_1, scale1, shift1);
        }

        _mm512_store_ps(out0,      z0_0);
        _mm512_store_ps(out0 + 16, z1_0);
        _mm512_store_ps(out0 + 32, z2_0);
        _mm512_store_ps(out0 + 48, z3_0);

        _mm512_store_ps(out1,      z0_1);
        _mm512_store_ps(out1 + 16, z1_1);
        _mm512_store_ps(out1 + 32, z2_1);
        _mm512_store_ps(out1 + 48, z3_1);
    }
}

void conv_1x1_bn_stride1_chwc_yolov8l_flat_6x32_omp(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel_paired,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    int output_C,
    float* __restrict__ output,
    int num_threads
) {
    const int in_blocks  = input_C >> 4;
    const int out_blocks = output_C >> 4;
    const int ob_pairs   = out_blocks >> 1;

    const int N                   = H * W;
    const ptrdiff_t plane_stride  = (ptrdiff_t)N * 16;
    const ptrdiff_t k_pair_stride = (ptrdiff_t)in_blocks * 512;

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
            const int strip_len = p_strip_end - p_strip_start;

            const float* const in_strip_base = input  + (ptrdiff_t)p_strip_start * 16;
            float* const out_ob0_strip       = output + (ptrdiff_t)ob * plane_stride + (ptrdiff_t)p_strip_start * 16;
            const float* const k_obp_base    = kernel_paired + (ptrdiff_t)obp * k_pair_stride;
            const float* const scale0_ptr    = bn_scale + ob * 16;
            const float* const shift0_ptr    = bn_shift + ob * 16;

            if (in_blocks <= ib_tile) {
                conv_1x1_bn_tile_pass_agu(
                    in_strip_base, plane_stride, plane_stride, in_blocks,
                    k_obp_base, scale0_ptr, shift0_ptr,
                    out_ob0_strip, strip_len, true, true
                );
            } else {
                conv_1x1_bn_tile_pass_agu(
                    in_strip_base, plane_stride, plane_stride, ib_tile,
                    k_obp_base, scale0_ptr, shift0_ptr,
                    out_ob0_strip, strip_len, true, false
                );

                int ib_start = ib_tile;
                for (; ib_start + ib_tile < in_blocks; ib_start += ib_tile) {
                    conv_1x1_bn_tile_pass_agu(
                        in_strip_base + (ptrdiff_t)ib_start * plane_stride,
                        plane_stride, plane_stride, ib_tile,
                        k_obp_base + (ptrdiff_t)ib_start * 512,
                        scale0_ptr, shift0_ptr,
                        out_ob0_strip, strip_len, false, false
                    );
                }

                conv_1x1_bn_tile_pass_agu(
                    in_strip_base + (ptrdiff_t)ib_start * plane_stride,
                    plane_stride, plane_stride, in_blocks - ib_start,
                    k_obp_base + (ptrdiff_t)ib_start * 512,
                    scale0_ptr, shift0_ptr,
                    out_ob0_strip, strip_len, false, true
                );
            }
        }
    }
}

// ============================================================================
// 2. POINTER-STEPPED FUSED 3x3 CONV + BATCHNORM (6x32, Simple [base+disp] AGUs)
// ============================================================================

static inline __attribute__((always_inline)) void conv_3x3_bn_strip_pass_agu(
    const float* __restrict__ in_ch_ptr,
    int H, int W,
    const float* __restrict__ k_pair_ib_base,
    const float* __restrict__ bn_scale0,
    const float* __restrict__ bn_shift0,
    float* __restrict__ out_ob0_strip,
    ptrdiff_t out_plane_stride,
    int out_H, int ow_strip_start, int ow_strip_end,
    const int stride,
    const bool is_first_ib,
    const bool is_last_ib,
    const bool has_left_border
) {
    const ptrdiff_t row_stride     = (ptrdiff_t)W * 16;
    const ptrdiff_t out_row_stride = (ptrdiff_t)(((W - 1) / stride) + 1) * 16;
    const int strip_len            = ow_strip_end - ow_strip_start;
    const int strip_rem            = strip_len % 6;

    // Compile-time constant byte offsets for [in_p + disp32] simple AGU addressing
    const int step1 = stride * 16;
    const int step2 = stride * 32;
    const int step3 = stride * 48;
    const int step4 = stride * 64;
    const int step5 = stride * 80;

    __m512 scale0, shift0, scale1, shift1;
    if (is_last_ib) {
        scale0 = _mm512_load_ps(bn_scale0);
        shift0 = _mm512_load_ps(bn_shift0);
        scale1 = _mm512_load_ps(bn_scale0 + 16);
        shift1 = _mm512_load_ps(bn_shift0 + 16);
    }

    float* out_row0 = out_ob0_strip;

    for (int oh = 0; oh < out_H; ++oh, out_row0 += out_row_stride) {
        int ow = ow_strip_start;
        float* out0 = out_row0;

        // 1. MAIN TILE LOOP: 6 pixels x 32 channels
        for (; ow <= ow_strip_end - 6; ow += 6, out0 += 96) {
            float* const out1 = out0 + out_plane_stride;

            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 16);
            __m512 z2_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 32);
            __m512 z3_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 48);
            __m512 z4_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 64);
            __m512 z5_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 80);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 16);
            __m512 z2_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 32);
            __m512 z3_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 48);
            __m512 z4_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 64);
            __m512 z5_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 80);

            const float* k_ptr = k_pair_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_p_mid = in_ch_ptr + (ptrdiff_t)ih * row_stride + (ptrdiff_t)(ow * stride - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw, in_p_mid += 16) {
                        const float* in_p = in_p_mid;
                        const float* const k_ic_end = k_ptr + 512;

                        if (has_left_border) {
                            const bool iw0_valid = (ow * stride + kw - 1) >= 0;
                            const __mmask16 m0   = iw0_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;
                            const float* in_p0   = iw0_valid ? in_p_mid : (in_p_mid + 16);

                            for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1, in_p0 += 1) {
                                __m512 w = _mm512_load_ps(k_ptr);
                                z0_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[0]),     w, z0_0, m0);
                                z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step1]),  w, z1_0);
                                z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step2]),  w, z2_0);
                                z3_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step3]),  w, z3_0);
                                z4_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step4]),  w, z4_0);
                                z5_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step5]),  w, z5_0);

                                w = _mm512_load_ps(k_ptr + 16);
                                z0_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p0[0]),     w, z0_1, m0);
                                z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step1]),  w, z1_1);
                                z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step2]),  w, z2_1);
                                z3_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step3]),  w, z3_1);
                                z4_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step4]),  w, z4_1);
                                z5_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step5]),  w, z5_1);
                            }
                        } else {
                            for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1) {
                                __m512 w = _mm512_load_ps(k_ptr);
                                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[0]),     w, z0_0);
                                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step1]), w, z1_0);
                                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step2]), w, z2_0);
                                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step3]), w, z3_0);
                                z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step4]), w, z4_0);
                                z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step5]), w, z5_0);

                                w = _mm512_load_ps(k_ptr + 16);
                                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[0]),     w, z0_1);
                                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step1]), w, z1_1);
                                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step2]), w, z2_1);
                                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step3]), w, z3_1);
                                z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step4]), w, z4_1);
                                z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_p[step5]), w, z5_1);
                            }
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_ib) {
                z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
                z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);
                z2_0 = _mm512_fmadd_ps(z2_0, scale0, shift0);
                z3_0 = _mm512_fmadd_ps(z3_0, scale0, shift0);
                z4_0 = _mm512_fmadd_ps(z4_0, scale0, shift0);
                z5_0 = _mm512_fmadd_ps(z5_0, scale0, shift0);

                z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
                z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
                z2_1 = _mm512_fmadd_ps(z2_1, scale1, shift1);
                z3_1 = _mm512_fmadd_ps(z3_1, scale1, shift1);
                z4_1 = _mm512_fmadd_ps(z4_1, scale1, shift1);
                z5_1 = _mm512_fmadd_ps(z5_1, scale1, shift1);
            }

            _mm512_store_ps(out0,      z0_0);
            _mm512_store_ps(out0 + 16, z1_0);
            _mm512_store_ps(out0 + 32, z2_0);
            _mm512_store_ps(out0 + 48, z3_0);
            _mm512_store_ps(out0 + 64, z4_0);
            _mm512_store_ps(out0 + 80, z5_0);

            _mm512_store_ps(out1,      z0_1);
            _mm512_store_ps(out1 + 16, z1_1);
            _mm512_store_ps(out1 + 32, z2_1);
            _mm512_store_ps(out1 + 48, z3_1);
            _mm512_store_ps(out1 + 64, z4_1);
            _mm512_store_ps(out1 + 80, z5_1);
        }

        // 2. STRIP TAIL HANDLING: strip_rem == 4
        if (strip_rem == 4) {
            float* const out1 = out0 + out_plane_stride;

            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 16);
            __m512 z2_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 32);
            __m512 z3_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 48);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 16);
            __m512 z2_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 32);
            __m512 z3_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 48);

            const float* k_ptr = k_pair_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_p_mid = in_ch_ptr + (ptrdiff_t)ih * row_stride + (ptrdiff_t)(ow * stride - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw, in_p_mid += 16) {
                        const bool iw3_valid = (ow * stride + kw - 1 + 3 * stride) < W;
                        const __mmask16 m3   = iw3_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;
                        const float* in_p    = in_p_mid;
                        const float* in_p3   = iw3_valid ? (in_p_mid + step3) : in_p_mid;
                        const float* const k_ic_end = k_ptr + 512;

                        for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1, in_p3 += 1) {
                            __m512 w = _mm512_load_ps(k_ptr);
                            z0_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[0]),     w, z0_0);
                            z1_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step1]), w, z1_0);
                            z2_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step2]), w, z2_0);
                            z3_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[0]),    w, z3_0, m3);

                            w = _mm512_load_ps(k_ptr + 16);
                            z0_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[0]),     w, z0_1);
                            z1_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step1]), w, z1_1);
                            z2_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[step2]), w, z2_1);
                            z3_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p3[0]),    w, z3_1, m3);
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_ib) {
                z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
                z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);
                z2_0 = _mm512_fmadd_ps(z2_0, scale0, shift0);
                z3_0 = _mm512_fmadd_ps(z3_0, scale0, shift0);

                z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
                z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
                z2_1 = _mm512_fmadd_ps(z2_1, scale1, shift1);
                z3_1 = _mm512_fmadd_ps(z3_1, scale1, shift1);
            }

            _mm512_store_ps(out0,      z0_0);
            _mm512_store_ps(out0 + 16, z1_0);
            _mm512_store_ps(out0 + 32, z2_0);
            _mm512_store_ps(out0 + 48, z3_0);

            _mm512_store_ps(out1,      z0_1);
            _mm512_store_ps(out1 + 16, z1_1);
            _mm512_store_ps(out1 + 32, z2_1);
            _mm512_store_ps(out1 + 48, z3_1);

        // 3. STRIP TAIL HANDLING: strip_rem == 2
        } else if (strip_rem == 2) {
            float* const out1 = out0 + out_plane_stride;

            __m512 z0_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0);
            __m512 z1_0 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out0 + 16);

            __m512 z0_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1);
            __m512 z1_1 = is_first_ib ? _mm512_setzero_ps() : _mm512_load_ps(out1 + 16);

            const float* k_ptr = k_pair_ib_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* in_p_mid = in_ch_ptr + (ptrdiff_t)ih * row_stride + (ptrdiff_t)(ow * stride - 1) * 16;

                    for (int kw = 0; kw < 3; ++kw, in_p_mid += 16) {
                        const bool iw1_valid = (ow * stride + kw - 1 + stride) < W;
                        const __mmask16 m1   = iw1_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;
                        const float* in_p    = in_p_mid;
                        const float* in_p1   = iw1_valid ? (in_p_mid + step1) : in_p_mid;
                        const float* const k_ic_end = k_ptr + 512;

                        for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1, in_p1 += 1) {
                            __m512 w = _mm512_load_ps(k_ptr);
                            z0_0 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[0]),  w, z0_0);
                            z1_0 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[0]), w, z1_0, m1);

                            w = _mm512_load_ps(k_ptr + 16);
                            z0_1 = _mm512_fmadd_ps      (_mm512_set1_ps(in_p[0]),  w, z0_1);
                            z1_1 = _mm512_mask3_fmadd_ps(_mm512_set1_ps(in_p1[0]), w, z1_1, m1);
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_ib) {
                z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
                z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);

                z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
                z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
            }

            _mm512_store_ps(out0,      z0_0);
            _mm512_store_ps(out0 + 16, z1_0);

            _mm512_store_ps(out1,      z0_1);
            _mm512_store_ps(out1 + 16, z1_1);
        }
    }
}

static inline __attribute__((always_inline)) void conv_3x3_bn_strip_agu(
    const float* __restrict__ input,
    int H, int W, int in_blocks,
    const float* __restrict__ k_pair_ob_base,
    const float* __restrict__ bn_scale0,
    const float* __restrict__ bn_shift0,
    float* __restrict__ out_ob0_strip,
    ptrdiff_t out_plane_stride,
    int out_H, int ow_strip_start, int ow_strip_end,
    const int stride,
    const bool has_left_border
) {
    const ptrdiff_t in_plane_stride = (ptrdiff_t)H * W * 16;
    const ptrdiff_t k_ib_stride     = 4608; // 9 * 16 * 32

    if (in_blocks == 1) {
        conv_3x3_bn_strip_pass_agu(
            input, H, W, k_pair_ob_base, bn_scale0, bn_shift0,
            out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end,
            stride, true, true, has_left_border
        );
        return;
    }

    conv_3x3_bn_strip_pass_agu(
        input, H, W, k_pair_ob_base, bn_scale0, bn_shift0,
        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end,
        stride, true, false, has_left_border
    );

    const float* in_ch_ptr = input + in_plane_stride;
    const float* k_ib_ptr  = k_pair_ob_base + k_ib_stride;

    for (int ib = 1; ib < in_blocks - 1; ++ib, in_ch_ptr += in_plane_stride, k_ib_ptr += k_ib_stride) {
        conv_3x3_bn_strip_pass_agu(
            in_ch_ptr, H, W, k_ib_ptr, bn_scale0, bn_shift0,
            out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end,
            stride, false, false, has_left_border
        );
    }

    conv_3x3_bn_strip_pass_agu(
        in_ch_ptr, H, W, k_ib_ptr, bn_scale0, bn_shift0,
        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end,
        stride, false, true, has_left_border
    );
}

void conv_3x3_bn(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel_paired,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    int output_C,
    int stride,
    float* __restrict__ output,
    int num_threads
) {
    const int in_blocks  = input_C >> 4;
    const int out_blocks = output_C >> 4;
    const int ob_pairs   = out_blocks >> 1;

    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;

    const ptrdiff_t out_plane_stride = (ptrdiff_t)out_H * out_W * 16;
    const ptrdiff_t k_pair_stride    = (ptrdiff_t)in_blocks * 4608;

    const int w_strip     = (stride == 1) ? 36 : 12;
    const int num_strips  = (out_W + w_strip - 1) / w_strip;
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
            const int ow_strip_start = strip_idx * w_strip;
            int ow_strip_end = ow_strip_start + w_strip;
            if (ow_strip_end > out_W) ow_strip_end = out_W;

            float* const out_ob0_strip     = output + (ptrdiff_t)ob * out_plane_stride + (ptrdiff_t)ow_strip_start * 16;
            const float* const k_obp_base  = kernel_paired + (ptrdiff_t)obp * k_pair_stride;
            const float* const scale0_ptr  = bn_scale + ob * 16;
            const float* const shift0_ptr  = bn_shift + ob * 16;

            if (stride == 1) {
                if (strip_idx == 0) {
                    conv_3x3_bn_strip_agu(
                        input, H, W, in_blocks, k_obp_base, scale0_ptr, shift0_ptr,
                        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end, 1, true
                    );
                } else {
                    conv_3x3_bn_strip_agu(
                        input, H, W, in_blocks, k_obp_base, scale0_ptr, shift0_ptr,
                        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end, 1, false
                    );
                }
            } else {
                if (strip_idx == 0) {
                    conv_3x3_bn_strip_agu(
                        input, H, W, in_blocks, k_obp_base, scale0_ptr, shift0_ptr,
                        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end, 2, true
                    );
                } else {
                    conv_3x3_bn_strip_agu(
                        input, H, W, in_blocks, k_obp_base, scale0_ptr, shift0_ptr,
                        out_ob0_strip, out_plane_stride, out_H, ow_strip_start, ow_strip_end, 2, false
                    );
                }
            }
        }
    }
}
