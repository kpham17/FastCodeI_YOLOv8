#include "batchnorm.h"
#include "conv_layer.h"
#include "silu.h"
#include "silu_v2.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double reference_silu(double x)
{
    return x / (1.0 + exp(-x));
}

static int check_silu(void)
{
    float input[137], output[137];
    double worst = 0.0;
    for (size_t count = 0; count <= 137; ++count) {
        for (size_t i = 0; i < 137; ++i) {
            input[i] = ((int)((i * 3571 + count * 7919) % 2001) - 1000) / 40.0f;
            output[i] = NAN;
        }
        input[3] = -100.0f;
        input[6] = 100.0f;
        input[8] = -0.0f;
        input[10] = -0.00001f;
        input[11] = 0.00001f;
        silu_f32(input, output, count);
        for (size_t i = 0; i < count; ++i) {
            double expected = reference_silu(input[i]);
            double error = fabs(expected - output[i]);
            if (!(error <= 1e-6 + 3e-7 * fabs(expected))) return 1;
            worst = fmax(worst, error);
        }
        for (size_t i = count; i < 137; ++i) if (!isnan(output[i])) return 1;
        silu_f32(input, input, count);
        for (size_t i = 0; i < count; ++i) if (input[i] != output[i]) return 1;
    }
    float special[] = {-INFINITY, INFINITY, NAN, -0.0f};
    silu_f32(special, special, 4);
    if (!isnan(special[0]) || special[1] != INFINITY ||
        !isnan(special[2]) || !signbit(special[3])) return 1;
    float edges[] = {-80.0f, 80.0f, -79.99f, 79.99f, -24.0f, 24.0f, -0.0f, 0.0f,
                     -80.01f, 80.01f, -INFINITY, INFINITY, NAN, -100.0f, 100.0f, 0.5f};
    silu_f32(edges, output, sizeof(edges) / sizeof(edges[0]));
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) {
        double expected = reference_silu(edges[i]);
        if (isnan(expected)) {
            if (!isnan(output[i])) return 1;
        } else if (isinf(expected)) {
            if (output[i] != expected) return 1;
        } else {
            double error = fabs(expected - output[i]);
            if (!(error <= 1e-6 + 3e-7 * fabs(expected))) return 1;
            worst = fmax(worst, error);
        }
    }
    printf("SiLU max_abs=%.3g across lengths 0 through 137\n", worst);
    return 0;
}

static int check_prepared(int with_bias, conv_activation activation)
{
    const conv2d_spec spec = {3, 32, 3, 2};
    const int h = 20, w = 16, channels = spec.output_channels;
    float weights[32 * 3 * 9], bias[32], mean[32], variance[32], gamma[32], beta[32];
    const conv_batchnorm bn = {mean, variance, gamma, beta, 1e-5f, 32};
    for (size_t i = 0; i < sizeof(weights) / sizeof(*weights); ++i)
        weights[i] = ((int)(i % 21) - 10) / 40.0f;
    for (int c = 0; c < channels; ++c) {
        bias[c] = (c - 15) * 0.03125f;
        mean[c] = (c - 15) * 0.00390625f;
        variance[c] = (c + 1) * 0.0625f;
        gamma[c] = (c - 15) * 0.125f;
        beta[c] = (c - 15) * 0.0078125f;
    }
    const float *bias_ptr = with_bias ? bias : NULL;
    conv_layer unfolded = {0}, folded = {0};
    conv2d_extent shape;
    if (conv2d_output_shape(spec, h, w, &shape) ||
        conv_layer_prepare(&unfolded, spec, CONV_IDENTITY, weights, 32 * 3 * 9,
                           bias_ptr, with_bias ? 32 : 0, NULL) ||
        conv_layer_prepare(&folded, spec, activation, weights, 32 * 3 * 9,
                           bias_ptr, with_bias ? 32 : 0, &bn)) exit(2);
    float *input = _mm_malloc(shape.input_count * sizeof(float), 64);
    float *expected = _mm_malloc(shape.output_count * sizeof(float), 64);
    float *actual = _mm_malloc(shape.output_count * sizeof(float), 64);
    float *scale = _mm_malloc(32 * sizeof(float), 64);
    float *offset = _mm_malloc(32 * sizeof(float), 64);
    if (!input || !expected || !actual || !scale || !offset) exit(2);
    for (size_t i = 0; i < shape.input_count; ++i)
        input[i] = i % 16 < 3 ? ((int)(i % 51) - 25) * 0.03125f : 0.0f;
    for (size_t i = 0; i < shape.output_count; ++i) actual[i] = expected[i] = NAN;
    if (conv_layer_forward(&unfolded, h, w, input, shape.input_count, expected, shape.output_count) ||
        conv_layer_forward(&folded, h, w, input, shape.input_count, actual, shape.output_count) ||
        fast_batchnorm_prepare(scale, offset, channels, mean, variance, gamma, beta, bn.epsilon) ||
        fast_batchnorm_apply(expected, expected, 1, shape.height, shape.width, channels, scale, offset))
        exit(2);
    double worst = 0.0;
    size_t violations = 0;
    for (size_t i = 0; i < shape.output_count; ++i) {
        double want = activation == CONV_SILU ? reference_silu(expected[i]) : expected[i];
        double error = fabs(actual[i] - want);
        worst = fmax(worst, error);
        violations += !(error <= 2e-5 + 2e-5 * fabs(want));
    }
    printf("Folded Conv bias=%d activation=%d max_abs=%.3g violations=%zu\n",
           with_bias, activation, worst, violations);
    conv_layer_destroy(&folded);
    conv_layer_destroy(&folded);
    conv_layer_destroy(&unfolded);
    _mm_free(offset);
    _mm_free(scale);
    _mm_free(actual);
    _mm_free(expected);
    _mm_free(input);
    return violations != 0;
}

static int check_fused_batchnorm(void)
{
    const conv2d_spec spec = {16, 32, 1, 1};
    const float a = 0x1.000002p+0f;
    const float shift = -0x1.000006p+0f;
    const float expected = fmaf(0x1.000004p+0f, a, shift);
    float weights[32 * 16] = {0}, mean[32] = {0}, variance[32], gamma[32], beta[32];
    _Alignas(64) float input[16 * 10], output[32 * 10];
    for (int c = 0; c < 32; ++c) {
        weights[c * 16] = a;
        variance[c] = 1.0f;
        gamma[c] = a;
        beta[c] = shift;
    }
    for (int i = 0; i < 16 * 10; ++i) input[i] = a;

    const conv_batchnorm bn = {mean, variance, gamma, beta, 0.0f, 32};
    conv_layer layer = {0};
    if (conv_layer_prepare(&layer, spec, CONV_IDENTITY, weights, 32 * 16, NULL, 0, &bn))
        return 1;
    int status = conv_layer_forward(&layer, 2, 5, input, 16 * 10, output, 32 * 10);
    conv_layer_destroy(&layer);
    if (status) return 1;
    for (int i = 0; i < 32 * 10; ++i) {
        if (output[i] != expected) {
            fprintf(stderr, "Fused Conv+BN output[%d]: got %a, expected %a\n", i, output[i], expected);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    return check_silu() | check_prepared(0, CONV_IDENTITY) | check_prepared(1, CONV_SILU) |
           check_fused_batchnorm();
}
