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

void chw32_silu(const float *input, int h, int w, int c, float *output, int threads) {
    const ptrdiff_t chunks = (ptrdiff_t)h * w * (chw32_channels(c) / 32);
    const SiluConsts256 sc = init_silu_consts_256();
    #pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1 && chunks >= 512)
    for (ptrdiff_t i = 0; i < chunks; ++i) {
        const float *src = input + i * 32;
        avx256_silu_store32(_mm512_load_ps(src), _mm512_load_ps(src + 16),
                           sc, output + i * 32);
    }
}
