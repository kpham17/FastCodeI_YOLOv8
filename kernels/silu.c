#include "silu.h"

#include <immintrin.h>
#include <math.h>

/* Phase 2's guarded AVX2 candidate: range-reduced Taylor expansion with
 * one Newton refinement of the reciprocal. Only called for |x| <= 80. */
static inline __m256 silu8(__m256 x)
{
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 exponent = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
    const __m256 nearest = _mm256_round_ps(
        _mm256_mul_ps(exponent, _mm256_set1_ps(1.4426950408889634f)),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i k = _mm256_cvttps_epi32(nearest);
    const __m256 r = _mm256_fnmadd_ps(nearest, _mm256_set1_ps(0.6931471805599453f), exponent);
    const __m256 power = _mm256_castsi256_ps(_mm256_add_epi32(
        _mm256_slli_epi32(k, 23), _mm256_set1_epi32(1065353216)));
    __m256 p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 120.0f),
                              _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(r, p, one);
    p = _mm256_fmadd_ps(r, p, one);
    const __m256 denom = _mm256_fmadd_ps(p, power, one);
    const __m256 estimate = _mm256_rcp_ps(denom);
    const __m256 residual = _mm256_fnmadd_ps(denom, estimate, one);
    return _mm256_mul_ps(x, _mm256_fmadd_ps(estimate, residual, estimate));
}

static float silu_scalar(float x)
{
    double z = x;
    double e = exp(-fabs(z));
    return (float)((z < 0.0 ? z * e : z) / (1.0 + e));
}

void silu_f32(const float *input, float *output, size_t count)
{
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256 limit = _mm256_set1_ps(80.0f);
    size_t i = 0;
    for (; count - i >= 8; i += 8) {
        __m256 x = _mm256_loadu_ps(input + i);
        __m256 safe = _mm256_cmp_ps(_mm256_andnot_ps(sign, x), limit, _CMP_LE_OQ);
        if (_mm256_movemask_ps(safe) == 0xff)
            _mm256_storeu_ps(output + i, silu8(x));
        else
            for (size_t lane = 0; lane < 8; ++lane)
                output[i + lane] = silu_scalar(input[i + lane]);
    }
    for (; i < count; ++i) output[i] = silu_scalar(input[i]);
}
