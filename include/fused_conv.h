#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdbool.h>
#include <stddef.h>

// ============================================================================
// Hoisted 256-bit AVX2 Taylor SiLU Constants & Contiguous 32-Float Store Helper
// - Pinned in ymm16..ymm23 (EVEX upper register bank) -> 0-cycle access,
//   0 memory broadcasts, and 0 register spills alongside ymm0..ymm15.
// - Writes 32 contiguous floats (128 bytes = 2 full cache lines) for CHW32.
// ============================================================================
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

/* One Newton refinement retains the existing reciprocal estimate and
 * polynomial while meeting the standalone FP32 acceptance tolerance. */
static inline __attribute__((always_inline)) __m256 silu_refine_reciprocal(__m256 denominator)
{
    const __m256 estimate = _mm256_rcp14_ps(denominator);
    const __m256 error = _mm256_fnmadd_ps(denominator, estimate, _mm256_set1_ps(1.0f));
    return _mm256_fmadd_ps(estimate, error, estimate);
}

static inline __attribute__((always_inline)) void avx256_silu_store32(
    __m512 v0,
    __m512 v1,
    const SiluConsts256 sc,
    float* __restrict__ dst
) {
    __m256 ymm0 = _mm512_castps512_ps256(v0);
    __m256 ymm1 = _mm512_extractf32x8_ps(v0, 1);
    __m256 ymm2 = _mm512_castps512_ps256(v1);
    __m256 ymm3 = _mm512_extractf32x8_ps(v1, 1);

    __m256 ymm8  = _mm256_xor_ps(ymm0, sc.neg_mask);
    __m256 ymm9  = _mm256_xor_ps(ymm1, sc.neg_mask);
    __m256 ymm10 = _mm256_xor_ps(ymm2, sc.neg_mask);
    __m256 ymm11 = _mm256_xor_ps(ymm3, sc.neg_mask);

    // Keep the reconstructed exponent in the normal FP32 exponent range.
    const __m256 low = _mm256_set1_ps(-87.0f);
    const __m256 high = _mm256_set1_ps(87.0f);
    ymm8 = _mm256_min_ps(_mm256_max_ps(ymm8, low), high);
    ymm9 = _mm256_min_ps(_mm256_max_ps(ymm9, low), high);
    ymm10 = _mm256_min_ps(_mm256_max_ps(ymm10, low), high);
    ymm11 = _mm256_min_ps(_mm256_max_ps(ymm11, low), high);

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

    ymm12 = silu_refine_reciprocal(_mm256_fmadd_ps(ymm12, ymm4, sc.c1));
    ymm13 = silu_refine_reciprocal(_mm256_fmadd_ps(ymm13, ymm5, sc.c1));
    ymm14 = silu_refine_reciprocal(_mm256_fmadd_ps(ymm14, ymm6, sc.c1));
    ymm15 = silu_refine_reciprocal(_mm256_fmadd_ps(ymm15, ymm7, sc.c1));

    // Below the cutoff, finite inputs round to a negligible signed zero.
    // Multiplying this zero by -infinity also preserves SiLU's NaN result.
    ymm12 = _mm256_maskz_mov_ps(_mm256_cmp_ps_mask(ymm0, low, _CMP_NLE_UQ), ymm12);
    ymm13 = _mm256_maskz_mov_ps(_mm256_cmp_ps_mask(ymm1, low, _CMP_NLE_UQ), ymm13);
    ymm14 = _mm256_maskz_mov_ps(_mm256_cmp_ps_mask(ymm2, low, _CMP_NLE_UQ), ymm14);
    ymm15 = _mm256_maskz_mov_ps(_mm256_cmp_ps_mask(ymm3, low, _CMP_NLE_UQ), ymm15);

    _mm256_store_ps(dst,      _mm256_mul_ps(ymm0, ymm12));
    _mm256_store_ps(dst + 8,  _mm256_mul_ps(ymm1, ymm13));
    _mm256_store_ps(dst + 16, _mm256_mul_ps(ymm2, ymm14));
    _mm256_store_ps(dst + 24, _mm256_mul_ps(ymm3, ymm15));
}

// ============================================================================
// 1. CHW32 FUSED 1x1 CONV + BATCHNORM + SILU (6x32, Single-Base Simple AGUs)
// - Weight block per ib (32 ic x 32 oc) = 1024 floats = 4 KB (1 L1 way).
// - ib_tile = 4 -> 16 KB weights pinned in 4 L1 ways; input+output <= 15 KB.
// - Single output pointer `out` eliminates out1 AGU entirely.
// ============================================================================

static inline __attribute__((always_inline)) void fused_conv1x1_tile_chw32(
    const float* __restrict__ in_tile_start,
    ptrdiff_t in_plane_stride,
    int ib_count,
    const float* __restrict__ k_ob_base,
    const float* __restrict__ bn_scale_ob,
    const float* __restrict__ bn_shift_ob,
    float* __restrict__ out_ob_strip,
    int strip_len,
    const bool is_first_ib_block,
    const bool is_last_ib_block
) {
    __m512 scale0, shift0, scale1, shift1;
    SiluConsts256 sc;

    if (is_last_ib_block) {
        scale0 = _mm512_load_ps(bn_scale_ob);
        shift0 = _mm512_load_ps(bn_shift_ob);
        scale1 = _mm512_load_ps(bn_scale_ob + 16);
        shift1 = _mm512_load_ps(bn_shift_ob + 16);
        sc = init_silu_consts_256();
    }

    float* out = out_ob_strip;
    float* const out_main_end = out + (strip_len / 6) * 192; // 6 pixels * 32 floats
    const float* in_tile = in_tile_start;

    // 1. MAIN TILE LOOP: 6 pixels x 32 channels (single `out` pointer, 192 floats/iter)
    while (out < out_main_end) {
        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out);
        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 16);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 32);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 48);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 64);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 80);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 96);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 112);
        __m512 z4_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 128);
        __m512 z4_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 144);
        __m512 z5_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 160);
        __m512 z5_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 176);

        const float* k_ptr = k_ob_base;

        // Count channel blocks without constructing an input pointer past the tensor.
        for (int ib = 0; ib < ib_count; ++ib) {
            const float* in_ib = in_tile + (ptrdiff_t)ib * in_plane_stride;
            const float* const k_ic_end = k_ptr + 1024; // 32 ic * 32 oc = 4 KB (1 L1 way)
            for (; k_ptr < k_ic_end; k_ptr += 32, in_ib += 1) {
                __m512 w = _mm512_load_ps(k_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),   w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]),  w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]),  w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[96]),  w, z3_0);
                z4_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[128]), w, z4_0);
                z5_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[160]), w, z5_0);

                w = _mm512_load_ps(k_ptr + 16);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),   w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]),  w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]),  w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[96]),  w, z3_1);
                z4_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[128]), w, z4_1);
                z5_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[160]), w, z5_1);
            }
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

            avx256_silu_store32(z0_0, z0_1, sc, out);
            avx256_silu_store32(z1_0, z1_1, sc, out + 32);
            avx256_silu_store32(z2_0, z2_1, sc, out + 64);
            avx256_silu_store32(z3_0, z3_1, sc, out + 96);
            avx256_silu_store32(z4_0, z4_1, sc, out + 128);
            avx256_silu_store32(z5_0, z5_1, sc, out + 160);
        } else {
            _mm512_store_ps(out,       z0_0);
            _mm512_store_ps(out + 16,  z0_1);
            _mm512_store_ps(out + 32,  z1_0);
            _mm512_store_ps(out + 48,  z1_1);
            _mm512_store_ps(out + 64,  z2_0);
            _mm512_store_ps(out + 80,  z2_1);
            _mm512_store_ps(out + 96,  z3_0);
            _mm512_store_ps(out + 112, z3_1);
            _mm512_store_ps(out + 128, z4_0);
            _mm512_store_ps(out + 144, z4_1);
            _mm512_store_ps(out + 160, z5_0);
            _mm512_store_ps(out + 176, z5_1);
        }

        out     += 192;
        in_tile += 192;
    }

    // 2. FINAL STRIP TAIL: Guaranteed 4 pixels when strip_len % 6 != 0
    if ((strip_len % 6) != 0) {
        __m512 z0_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out);
        __m512 z0_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 16);
        __m512 z1_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 32);
        __m512 z1_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 48);
        __m512 z2_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 64);
        __m512 z2_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 80);
        __m512 z3_0 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 96);
        __m512 z3_1 = is_first_ib_block ? _mm512_setzero_ps() : _mm512_load_ps(out + 112);

        const float* k_ptr = k_ob_base;

        // Count channel blocks without constructing an input pointer past the tensor.
        for (int ib = 0; ib < ib_count; ++ib) {
            const float* in_ib = in_tile + (ptrdiff_t)ib * in_plane_stride;
            const float* const k_ic_end = k_ptr + 1024;
            for (; k_ptr < k_ic_end; k_ptr += 32, in_ib += 1) {
                __m512 w = _mm512_load_ps(k_ptr);
                z0_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_0);
                z1_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z1_0);
                z2_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]), w, z2_0);
                z3_0 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[96]), w, z3_0);

                w = _mm512_load_ps(k_ptr + 16);
                z0_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[0]),  w, z0_1);
                z1_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[32]), w, z1_1);
                z2_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[64]), w, z2_1);
                z3_1 = _mm512_fmadd_ps(_mm512_set1_ps(in_ib[96]), w, z3_1);
            }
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

            avx256_silu_store32(z0_0, z0_1, sc, out);
            avx256_silu_store32(z1_0, z1_1, sc, out + 32);
            avx256_silu_store32(z2_0, z2_1, sc, out + 64);
            avx256_silu_store32(z3_0, z3_1, sc, out + 96);
        } else {
            _mm512_store_ps(out,       z0_0);
            _mm512_store_ps(out + 16,  z0_1);
            _mm512_store_ps(out + 32,  z1_0);
            _mm512_store_ps(out + 48,  z1_1);
            _mm512_store_ps(out + 64,  z2_0);
            _mm512_store_ps(out + 80,  z2_1);
            _mm512_store_ps(out + 96,  z3_0);
            _mm512_store_ps(out + 112, z3_1);
        }
    }
}

void fused_conv_1x1_kernel_chw32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel_chw32,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    int output_C,
    float* __restrict__ output,
    int num_threads
) {
    const int in_blocks  = input_C >> 5;  // 32 input channels per block
    const int out_blocks = output_C >> 5; // 32 output channels per block

    const int N                  = H * W;
    const ptrdiff_t plane_stride = (ptrdiff_t)N * 32;
    const ptrdiff_t k_ob_stride  = (ptrdiff_t)in_blocks * 1024; // 4 KB per ib

    // ib_tile = 4 pins 4 * 4 KB = 16 KB (4 L1 ways) of weights in 32 KB L1D
    const int ib_tile     = 4;
    const int p_strip     = 24; // 24 pixels * 128 B = 3 KB output (<1 L1 way)
    const int num_strips  = (N + p_strip - 1) / p_strip;
    const int total_tasks = out_blocks * num_strips;

    #pragma omp parallel num_threads(num_threads > 0 ? num_threads : omp_get_max_threads())
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        const int base_chunk = total_tasks / nthreads;
        const int remainder  = total_tasks % nthreads;
        const int task_start = tid * base_chunk + (tid < remainder ? tid : remainder);
        const int task_end   = task_start + base_chunk + (tid < remainder ? 1 : 0);

        for (int task = task_start; task < task_end; ++task) {
            const int ob        = task / num_strips;
            const int strip_idx = task % num_strips;

            const int p_strip_start = strip_idx * p_strip;
            int p_strip_end = p_strip_start + p_strip;
            if (p_strip_end > N) p_strip_end = N;
            const int strip_len = p_strip_end - p_strip_start;

            const float* const in_strip_base = input  + (ptrdiff_t)p_strip_start * 32;
            float* const out_ob_strip        = output + (ptrdiff_t)ob * plane_stride + (ptrdiff_t)p_strip_start * 32;
            const float* const k_ob_base     = kernel_chw32 + (ptrdiff_t)ob * k_ob_stride;
            const float* const scale_ptr     = bn_scale + ob * 32;
            const float* const shift_ptr     = bn_shift + ob * 32;

            if (in_blocks <= ib_tile) {
                fused_conv1x1_tile_chw32(
                    in_strip_base, plane_stride, in_blocks,
                    k_ob_base, scale_ptr, shift_ptr,
                    out_ob_strip, strip_len, true, true
                );
            } else {
                fused_conv1x1_tile_chw32(
                    in_strip_base, plane_stride, ib_tile,
                    k_ob_base, scale_ptr, shift_ptr,
                    out_ob_strip, strip_len, true, false
                );

                int ib_start = ib_tile;
                for (; ib_start + ib_tile < in_blocks; ib_start += ib_tile) {
                    fused_conv1x1_tile_chw32(
                        in_strip_base + (ptrdiff_t)ib_start * plane_stride,
                        plane_stride, ib_tile,
                        k_ob_base + (ptrdiff_t)ib_start * 1024,
                        scale_ptr, shift_ptr,
                        out_ob_strip, strip_len, false, false
                    );
                }

                fused_conv1x1_tile_chw32(
                    in_strip_base + (ptrdiff_t)ib_start * plane_stride,
                    plane_stride, in_blocks - ib_start,
                    k_ob_base + (ptrdiff_t)ib_start * 1024,
                    scale_ptr, shift_ptr,
                    out_ob_strip, strip_len, false, true
                );
            }
        }
    }
}


// ============================================================================
// 2. CHW32 FUSED 3x3 CONV + BATCHNORM + SILU (6x32, Pinned 18KB L1 Weights)
// - Each CHW32 input block (32 ic) is split into two 16-ic half-passes
//   (9 * 16 * 32 floats = 18 KB = 4.5 L1 ways) so weights stay pinned in L1
//   without thrashing across the 32 KB 8-way cache.
// - Single `out` pointer eliminates out1 AGU arithmetic across all 3x3 loops.
// ============================================================================

static inline __attribute__((always_inline)) void fused_conv_3x3_strip_half_pass_chw32(
    const float* __restrict__ in_half_ptr,
    int H, int W,
    const float* __restrict__ k_half_base,
    const float* __restrict__ bn_scale_ob,
    const float* __restrict__ bn_shift_ob,
    float* __restrict__ out_ob_strip,
    int out_H, int ow_strip_start, int ow_strip_end,
    const int stride,
    const bool is_first_pass,
    const bool is_last_pass,
    const bool has_left_border
) {
    const ptrdiff_t row_stride     = (ptrdiff_t)W * 32;
    const ptrdiff_t out_row_stride = (ptrdiff_t)(((W - 1) / stride) + 1) * 32;
    const int strip_len            = ow_strip_end - ow_strip_start;
    const int strip_rem            = strip_len % 6;

    // Compile-time constant float offsets for [in_p + disp32] 1-cycle simple AGUs
    const int step1 = stride * 32;
    const int step2 = stride * 64;
    const int step3 = stride * 96;
    const int step4 = stride * 128;
    const int step5 = stride * 160;

    __m512 scale0, shift0, scale1, shift1;
    SiluConsts256 sc;
    if (is_last_pass) {
        scale0 = _mm512_load_ps(bn_scale_ob);
        shift0 = _mm512_load_ps(bn_shift_ob);
        scale1 = _mm512_load_ps(bn_scale_ob + 16);
        shift1 = _mm512_load_ps(bn_shift_ob + 16);
        sc = init_silu_consts_256();
    }

    for (int oh = 0; oh < out_H; ++oh) {
        int ow = ow_strip_start;
        float* out = out_ob_strip + (ptrdiff_t)oh * out_row_stride;

        // 1. MAIN TILE LOOP: 6 pixels x 32 channels (single `out` AGU)
        for (; ow <= ow_strip_end - 6; ow += 6, out += 192) {
            __m512 z0_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out);
            __m512 z0_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 16);
            __m512 z1_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 32);
            __m512 z1_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 48);
            __m512 z2_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 64);
            __m512 z2_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 80);
            __m512 z3_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 96);
            __m512 z3_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 112);
            __m512 z4_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 128);
            __m512 z4_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 144);
            __m512 z5_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 160);
            __m512 z5_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 176);

            const float* k_ptr = k_half_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* row = in_half_ptr + (ptrdiff_t)ih * row_stride;

                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * stride + kw - 1;
                        // Anchor the left-border tap to the first valid pixel.
                        const ptrdiff_t adjust = iw < 0 ? 32 : 0;
                        const float* in_p_mid = row + ((ptrdiff_t)iw * 32 + adjust);
                        const float* in_p = in_p_mid;
                        const float* const k_ic_end = k_ptr + 512; // 16 ic * 32 oc = 2 KB

                        if (has_left_border) {
                            const bool iw0_valid = iw >= 0;
                            const __mmask16 m0   = iw0_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;

                            for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1) {
                                __m512 w0  = _mm512_load_ps(k_ptr);
                                __m512 w1  = _mm512_load_ps(k_ptr + 16);
                                __m512 in0 = _mm512_set1_ps(in_p[0]);
                                z0_0 = _mm512_mask3_fmadd_ps(in0, w0, z0_0, m0);
                                z0_1 = _mm512_mask3_fmadd_ps(in0, w1, z0_1, m0);

                                __m512 in1 = _mm512_set1_ps(in_p[step1 - adjust]);
                                z1_0 = _mm512_fmadd_ps(in1, w0, z1_0);
                                z1_1 = _mm512_fmadd_ps(in1, w1, z1_1);

                                __m512 in2 = _mm512_set1_ps(in_p[step2 - adjust]);
                                z2_0 = _mm512_fmadd_ps(in2, w0, z2_0);
                                z2_1 = _mm512_fmadd_ps(in2, w1, z2_1);

                                __m512 in3 = _mm512_set1_ps(in_p[step3 - adjust]);
                                z3_0 = _mm512_fmadd_ps(in3, w0, z3_0);
                                z3_1 = _mm512_fmadd_ps(in3, w1, z3_1);

                                __m512 in4 = _mm512_set1_ps(in_p[step4 - adjust]);
                                z4_0 = _mm512_fmadd_ps(in4, w0, z4_0);
                                z4_1 = _mm512_fmadd_ps(in4, w1, z4_1);

                                __m512 in5 = _mm512_set1_ps(in_p[step5 - adjust]);
                                z5_0 = _mm512_fmadd_ps(in5, w0, z5_0);
                                z5_1 = _mm512_fmadd_ps(in5, w1, z5_1);
                            }
                        } else {
                            for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1) {
                                __m512 w0  = _mm512_load_ps(k_ptr);
                                __m512 w1  = _mm512_load_ps(k_ptr + 16);
                                __m512 in0 = _mm512_set1_ps(in_p[0]);
                                z0_0 = _mm512_fmadd_ps(in0, w0, z0_0);
                                z0_1 = _mm512_fmadd_ps(in0, w1, z0_1);

                                __m512 in1 = _mm512_set1_ps(in_p[step1]);
                                z1_0 = _mm512_fmadd_ps(in1, w0, z1_0);
                                z1_1 = _mm512_fmadd_ps(in1, w1, z1_1);

                                __m512 in2 = _mm512_set1_ps(in_p[step2]);
                                z2_0 = _mm512_fmadd_ps(in2, w0, z2_0);
                                z2_1 = _mm512_fmadd_ps(in2, w1, z2_1);

                                __m512 in3 = _mm512_set1_ps(in_p[step3]);
                                z3_0 = _mm512_fmadd_ps(in3, w0, z3_0);
                                z3_1 = _mm512_fmadd_ps(in3, w1, z3_1);

                                __m512 in4 = _mm512_set1_ps(in_p[step4]);
                                z4_0 = _mm512_fmadd_ps(in4, w0, z4_0);
                                z4_1 = _mm512_fmadd_ps(in4, w1, z4_1);

                                __m512 in5 = _mm512_set1_ps(in_p[step5]);
                                z5_0 = _mm512_fmadd_ps(in5, w0, z5_0);
                                z5_1 = _mm512_fmadd_ps(in5, w1, z5_1);
                            }
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_pass) {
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

                avx256_silu_store32(z0_0, z0_1, sc, out);
                avx256_silu_store32(z1_0, z1_1, sc, out + 32);
                avx256_silu_store32(z2_0, z2_1, sc, out + 64);
                avx256_silu_store32(z3_0, z3_1, sc, out + 96);
                avx256_silu_store32(z4_0, z4_1, sc, out + 128);
                avx256_silu_store32(z5_0, z5_1, sc, out + 160);
            } else {
                _mm512_store_ps(out,       z0_0);
                _mm512_store_ps(out + 16,  z0_1);
                _mm512_store_ps(out + 32,  z1_0);
                _mm512_store_ps(out + 48,  z1_1);
                _mm512_store_ps(out + 64,  z2_0);
                _mm512_store_ps(out + 80,  z2_1);
                _mm512_store_ps(out + 96,  z3_0);
                _mm512_store_ps(out + 112, z3_1);
                _mm512_store_ps(out + 128, z4_0);
                _mm512_store_ps(out + 144, z4_1);
                _mm512_store_ps(out + 160, z5_0);
                _mm512_store_ps(out + 176, z5_1);
            }
        }

        // 2. STRIP TAIL HANDLING: strip_rem == 4
        if (strip_rem == 4) {
            __m512 z0_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out);
            __m512 z0_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 16);
            __m512 z1_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 32);
            __m512 z1_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 48);
            __m512 z2_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 64);
            __m512 z2_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 80);
            __m512 z3_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 96);
            __m512 z3_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 112);

            const float* k_ptr = k_half_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* row = in_half_ptr + (ptrdiff_t)ih * row_stride;

                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * stride + kw - 1;
                        const float* in_p_mid = row + (ptrdiff_t)iw * 32;
                        const bool iw3_valid = (iw + 3 * stride) < W;
                        const __mmask16 m3   = iw3_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;
                        const float* in_p    = in_p_mid;
                        const float* in_p3   = iw3_valid ? (in_p_mid + step3) : in_p_mid;
                        const float* const k_ic_end = k_ptr + 512;

                        for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1, in_p3 += 1) {
                            __m512 w0  = _mm512_load_ps(k_ptr);
                            __m512 w1  = _mm512_load_ps(k_ptr + 16);
                            __m512 in0 = _mm512_set1_ps(in_p[0]);
                            z0_0 = _mm512_fmadd_ps(in0, w0, z0_0);
                            z0_1 = _mm512_fmadd_ps(in0, w1, z0_1);
                            __m512 in1 = _mm512_set1_ps(in_p[step1]);
                            z1_0 = _mm512_fmadd_ps(in1, w0, z1_0);
                            z1_1 = _mm512_fmadd_ps(in1, w1, z1_1);
                            __m512 in2 = _mm512_set1_ps(in_p[step2]);
                            z2_0 = _mm512_fmadd_ps(in2, w0, z2_0);
                            z2_1 = _mm512_fmadd_ps(in2, w1, z2_1);
                            __m512 in3 = _mm512_set1_ps(in_p3[0]);
                            z3_0 = _mm512_mask3_fmadd_ps(in3, w0, z3_0, m3);
                            z3_1 = _mm512_mask3_fmadd_ps(in3, w1, z3_1, m3);
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_pass) {
                z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
                z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);
                z2_0 = _mm512_fmadd_ps(z2_0, scale0, shift0);
                z3_0 = _mm512_fmadd_ps(z3_0, scale0, shift0);

                z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
                z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);
                z2_1 = _mm512_fmadd_ps(z2_1, scale1, shift1);
                z3_1 = _mm512_fmadd_ps(z3_1, scale1, shift1);

                avx256_silu_store32(z0_0, z0_1, sc, out);
                avx256_silu_store32(z1_0, z1_1, sc, out + 32);
                avx256_silu_store32(z2_0, z2_1, sc, out + 64);
                avx256_silu_store32(z3_0, z3_1, sc, out + 96);
            } else {
                _mm512_store_ps(out,       z0_0);
                _mm512_store_ps(out + 16,  z0_1);
                _mm512_store_ps(out + 32,  z1_0);
                _mm512_store_ps(out + 48,  z1_1);
                _mm512_store_ps(out + 64,  z2_0);
                _mm512_store_ps(out + 80,  z2_1);
                _mm512_store_ps(out + 96,  z3_0);
                _mm512_store_ps(out + 112, z3_1);
            }

        // 3. STRIP TAIL HANDLING: strip_rem == 2
        } else if (strip_rem == 2) {
            __m512 z0_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out);
            __m512 z0_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 16);
            __m512 z1_0 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 32);
            __m512 z1_1 = is_first_pass ? _mm512_setzero_ps() : _mm512_load_ps(out + 48);

            const float* k_ptr = k_half_base;

            for (int kh = 0; kh < 3; ++kh) {
                const int ih = oh * stride + kh - 1;

                if ((unsigned)ih < (unsigned)H) {
                    const float* row = in_half_ptr + (ptrdiff_t)ih * row_stride;

                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * stride + kw - 1;
                        const float* in_p_mid = row + (ptrdiff_t)iw * 32;
                        const bool iw1_valid = (iw + stride) < W;
                        const __mmask16 m1   = iw1_valid ? (__mmask16)0xFFFF : (__mmask16)0x0000;
                        const float* in_p    = in_p_mid;
                        const float* in_p1   = iw1_valid ? (in_p_mid + step1) : in_p_mid;
                        const float* const k_ic_end = k_ptr + 512;

                        for (; k_ptr < k_ic_end; k_ptr += 32, in_p += 1, in_p1 += 1) {
                            __m512 w0 = _mm512_load_ps(k_ptr);
                            __m512 w1 = _mm512_load_ps(k_ptr + 16);
                            __m512 in0 = _mm512_set1_ps(in_p[0]);
                            __m512 in1 = _mm512_set1_ps(in_p1[0]);
                            z0_0 = _mm512_fmadd_ps      (in0,  w0, z0_0);
                            z0_1 = _mm512_fmadd_ps      (in0,  w1, z0_1);
                            z1_0 = _mm512_mask3_fmadd_ps(in1, w0, z1_0, m1);
                            z1_1 = _mm512_mask3_fmadd_ps(in1, w1, z1_1, m1);
                        }
                    }
                } else {
                    k_ptr += 1536;
                }
            }

            if (is_last_pass) {
                z0_0 = _mm512_fmadd_ps(z0_0, scale0, shift0);
                z1_0 = _mm512_fmadd_ps(z1_0, scale0, shift0);

                z0_1 = _mm512_fmadd_ps(z0_1, scale1, shift1);
                z1_1 = _mm512_fmadd_ps(z1_1, scale1, shift1);

                avx256_silu_store32(z0_0, z0_1, sc, out);
                avx256_silu_store32(z1_0, z1_1, sc, out + 32);
            } else {
                _mm512_store_ps(out,      z0_0);
                _mm512_store_ps(out + 16, z0_1);
                _mm512_store_ps(out + 32, z1_0);
                _mm512_store_ps(out + 48, z1_1);
            }
        }
    }
}

static inline __attribute__((always_inline)) void fused_conv_3x3_strip_chw32(
    const float* __restrict__ input,
    int H, int W, int in_blocks,
    const float* __restrict__ k_ob_base,
    const float* __restrict__ bn_scale_ob,
    const float* __restrict__ bn_shift_ob,
    float* __restrict__ out_ob_strip,
    int out_H, int ow_strip_start, int ow_strip_end,
    const int stride,
    const bool has_left_border
) {
    const ptrdiff_t in_plane_stride = (ptrdiff_t)H * W * 32;
    const ptrdiff_t k_half_stride   = 4608; // 9 * 16 ic * 32 oc = 18 KB (4.5 L1 ways)
    const int total_half_passes     = in_blocks * 2;

    const float* in_half_ptr = input;
    const float* k_half_ptr  = k_ob_base;

    for (int pass = 0; pass < total_half_passes; ++pass) {
        const bool is_first = (pass == 0);
        const bool is_last  = (pass == total_half_passes - 1);

        fused_conv_3x3_strip_half_pass_chw32(
            in_half_ptr, H, W, k_half_ptr, bn_scale_ob, bn_shift_ob,
            out_ob_strip, out_H, ow_strip_start, ow_strip_end,
            stride, is_first, is_last, has_left_border
        );

        // Advance 16 channels within the CHW32 block on even passes,
        // or jump to the next CHW32 block on odd passes.
        if ((pass & 1) == 0) {
            in_half_ptr += 16;
        } else {
            in_half_ptr += (in_plane_stride - 16);
        }
        k_half_ptr += k_half_stride;
    }
}

void fused_conv_3x3_kernel_chw32(
    const float* __restrict__ input,
    int H, int W, int input_C,
    const float* __restrict__ kernel_chw32,
    const float* __restrict__ bn_scale,
    const float* __restrict__ bn_shift,
    int output_C,
    int stride,
    float* __restrict__ output,
    int num_threads
) {
    // 6x32 kernel, 32KB L1 cache (8 ways x 4KB/way)
    // Half-block weight footprint = 18 KB (4.5 ways); w_strip = 18 -> 2.25 KB output + 7.5 KB input <= 32 KB L1
    const int in_blocks  = input_C >> 5;  // 32 input channels per block
    const int out_blocks = output_C >> 5; // 32 output channels per block

    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;

    const ptrdiff_t out_plane_stride = (ptrdiff_t)out_H * out_W * 32;
    const ptrdiff_t k_ob_stride      = (ptrdiff_t)in_blocks * 9216; // 9 * 32 * 32

    const int w_strip     = (stride == 1) ? 18 : 12;
    const int num_strips  = (out_W + w_strip - 1) / w_strip;
    const int total_tasks = out_blocks * num_strips;

    #pragma omp parallel num_threads(num_threads > 0 ? num_threads : omp_get_max_threads())
    {
        const int tid      = omp_get_thread_num();
        const int nthreads = omp_get_num_threads();

        const int base_chunk = total_tasks / nthreads;
        const int remainder  = total_tasks % nthreads;
        const int task_start = tid * base_chunk + (tid < remainder ? tid : remainder);
        const int task_end   = task_start + base_chunk + (tid < remainder ? 1 : 0);

        for (int task = task_start; task < task_end; ++task) {
            const int ob        = task / num_strips;
            const int strip_idx = task % num_strips;

            const int ow_strip_start = strip_idx * w_strip;
            int ow_strip_end = ow_strip_start + w_strip;
            if (ow_strip_end > out_W) ow_strip_end = out_W;

            float* const out_ob_strip    = output + (ptrdiff_t)ob * out_plane_stride + (ptrdiff_t)ow_strip_start * 32;
            const float* const k_ob_base = kernel_chw32 + (ptrdiff_t)ob * k_ob_stride;
            const float* const scale_ptr = bn_scale + ob * 32;
            const float* const shift_ptr = bn_shift + ob * 32;

            fused_conv_3x3_strip_chw32(
                input, H, W, in_blocks, k_ob_base, scale_ptr, shift_ptr,
                out_ob_strip, out_H, ow_strip_start, ow_strip_end,
                stride, (strip_idx == 0)
            );
        }
    }
}