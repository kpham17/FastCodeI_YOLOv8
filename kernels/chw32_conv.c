#include "chw32.h"
#include "fused_conv.h"

void chw32_pack_rgb(const float *rgb, int h, int w, float *out) {
    const ptrdiff_t pixels = (ptrdiff_t)h * w;
    for (ptrdiff_t p = 0; p < pixels; ++p) {
        float *dst = out + p * 32;
        dst[0] = rgb[p * 3];
        dst[1] = rgb[p * 3 + 1];
        dst[2] = rgb[p * 3 + 2];
        for (int c = 3; c < 32; ++c) dst[c] = 0.0f;
    }
}

void chw32_pack_rgb_omp(const float *rgb,int h,int w,float *out,int threads) {
    const ptrdiff_t pixels=(ptrdiff_t)h*w;
    const int parallel=threads>1 && pixels>=4096;
    // Use temporal stores when one core can consume its just-packed data.
    const int streaming=parallel && pixels>=8192;
    #pragma omp parallel num_threads(threads > 0 ? threads : 1) if(parallel)
    {
        const __m512 zero=_mm512_setzero_ps();
        if (streaming) {
            #pragma omp for schedule(static) nowait
            for (ptrdiff_t i=0;i<pixels;++i) {
                float *dst=out+i*32;
                const __m512 rgb3=_mm512_maskz_loadu_ps(7,rgb+i*3);
                _mm512_stream_ps(dst,rgb3);
                _mm512_stream_ps(dst+16,zero);
            }
            _mm_sfence();
        } else {
            #pragma omp for schedule(static) nowait
            for (ptrdiff_t i=0;i<pixels;++i) {
                float *dst=out+i*32;
                const __m512 rgb3=_mm512_maskz_loadu_ps(7,rgb+i*3);
                _mm512_store_ps(dst,rgb3);
                _mm512_store_ps(dst+16,zero);
            }
        }
    }
}

void chw32_pack_weights(const float *oihw, int ci, int co, int k, float *packed) {
    const int tap_count = k * k;
    const int inner = k == 1 ? 32 : 16;
    for (int ob = 0; ob < chw32_channels(co); ob += 32)
        for (int ib = 0; ib < chw32_channels(ci); ib += inner)
            for (int tap = 0; tap < tap_count; ++tap)
                for (int i = ib; i < ib + inner; ++i)
                    for (int o = ob; o < ob + 32; ++o)
                        *packed++ = i < ci && o < co
                            ? oihw[((size_t)o * ci + i) * tap_count + tap] : 0.0f;
}

void chw32_prepare_bn(const float *mean, const float *variance, const float *gamma,
                      const float *beta, const float *conv_bias, float epsilon,
                      int c, float *scale, float *shift) {
    for (int i = 0; i < c; ++i) {
        scale[i] = gamma[i] / sqrtf(variance[i] + epsilon);
        shift[i] = beta[i] + ((conv_bias ? conv_bias[i] : 0.0f) - mean[i]) * scale[i];
    }
    for (int i = c; i < chw32_channels(c); ++i) {
        scale[i] = shift[i] = 0.0f;
    }
}

void chw32_conv(const float *input, int h, int w, int ci, const float *packed,
                int co, int k, int stride, const float *scale, const float *shift,
                float *output, int threads) {
    if (k == 1)
        fused_conv_1x1_kernel_chw32(input,h,w,chw32_channels(ci),packed,scale,shift,
                                   chw32_channels(co),output,threads);
    else
        fused_conv_3x3_kernel_chw32(input,h,w,ci,packed,scale,shift,
                                   chw32_channels(co),stride,output,threads);
}

static inline __m512 silu_zmm(__m512 x) {
    // Same range reduction, Taylor coefficients, and reciprocal as the fusion.
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_x = _mm512_sub_ps(_mm512_setzero_ps(), x);
    const __m512i power = _mm512_cvtps_epi32(_mm512_mul_ps(neg_x, _mm512_set1_ps(1.4426950408889634f)));
    const __m512 exp_power = _mm512_castsi512_ps(_mm512_add_epi32(
        _mm512_slli_epi32(power, 23), _mm512_castps_si512(one)));
    const __m512 r = _mm512_fnmadd_ps(_mm512_cvtepi32_ps(power),
                                     _mm512_set1_ps(0.6931471805599453f), neg_x);
    __m512 exp_r = _mm512_fmadd_ps(r, _mm512_set1_ps(1.0f / 120.0f), _mm512_set1_ps(1.0f / 24.0f));
    exp_r = _mm512_fmadd_ps(r, exp_r, _mm512_set1_ps(1.0f / 6.0f));
    exp_r = _mm512_fmadd_ps(r, exp_r, _mm512_set1_ps(0.5f));
    exp_r = _mm512_fmadd_ps(r, exp_r, one);
    exp_r = _mm512_fmadd_ps(r, exp_r, one);
    __m512 v = _mm512_mul_ps(x, _mm512_rcp14_ps(_mm512_fmadd_ps(exp_r, exp_power, one)));
    v = _mm512_mask_mov_ps(v, _mm512_cmp_ps_mask(x, _mm512_set1_ps(87.0f), _CMP_GE_OQ), x);
    return _mm512_mask_mov_ps(v, _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.0f), _CMP_LE_OQ),
                              _mm512_set1_ps(-0.0f));
}

void chw32_silu(const float *input, int h, int w, int c, float *output, int threads) {
    const ptrdiff_t chunks = (ptrdiff_t)h * w * (chw32_channels(c) / 32);
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && chunks >= 512)
    for (ptrdiff_t p = 0; p < chunks; ++p) {
        const ptrdiff_t i = p * 32;
        _mm512_store_ps(output + i, silu_zmm(_mm512_load_ps(input + i)));
        _mm512_store_ps(output + i + 16, silu_zmm(_mm512_load_ps(input + i + 16)));
    }
}

/* RGB is the external input. The output of the stem is directly CHW32. */
void chw32_stem_rgb(const float *rgb,int h,int w,const float *weights,
                   const float *scale,const float *shift,float *out,int threads) {
    const int oh=(h+1)/2, ow=(w+1)/2, band=12;
    const int tiles=(oh+band-1)/band;
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads>1)
    for (int i=0;i<tiles;++i) {
        const int first=i*band;
        const int last=first+band<oh?first+band:oh;
        fused_conv_3x3_strip_half_pass_chw32(rgb,h,w,weights,scale,shift,
            out+(ptrdiff_t)first*ow*32,first,last,0,ow,2,true,true,3,3);
    }
}
