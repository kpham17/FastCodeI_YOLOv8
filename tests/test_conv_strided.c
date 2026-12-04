#include "conv2D_newest.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float sample(size_t i)
{
    unsigned x = (unsigned)i * 1664525u + 1013904223u;
    return ((int)((x ^ (x >> 13)) % 401u) - 200) * 0.001f;
}

static int check_case(conv2d_spec spec, int h, int w)
{
    const int cin = spec.input_channels, cout = spec.output_channels;
    const int k = spec.kernel_size, stride = spec.stride;
    const int physical_c = cin == 3 ? 16 : cin;
    const size_t prefix = (size_t)h * w * 16;
    const size_t logical = (size_t)h * w * cin;
    const size_t weights_count = (size_t)cin * cout * k * k;
    conv2d_extent shape;
    if (conv2d_output_shape(spec, h, w, &shape)) return 1;
    if (shape.height != (h - 1) / stride + 1 || shape.width != (w - 1) / stride + 1 ||
        shape.input_count != (size_t)physical_c * h * w ||
        shape.output_count != (size_t)cout * shape.height * shape.width) return 1;
    size_t packed_count = conv2d_packed_count(spec);
    size_t out_guard = (size_t)shape.height * shape.width * 16;
    size_t input_total = shape.input_count + 2 * prefix;
    size_t output_total = shape.output_count + 2 * out_guard;
    float *input = _mm_malloc(input_total * sizeof(float), 64);
    float *snapshot = malloc(input_total * sizeof(float));
    float *output = _mm_malloc(output_total * sizeof(float), 64);
    float *weights = malloc(weights_count * sizeof(float));
    float *packed = _mm_malloc(packed_count * sizeof(float), 64);
    float *chw = malloc(logical * sizeof(float));
    if (!input || !snapshot || !output || !weights || !packed || !chw) exit(2);
    for (size_t i = 0; i < logical; ++i) chw[i] = sample(i);
    for (size_t i = 0; i < weights_count; ++i) weights[i] = (float)(i + 1);
    for (size_t i = 0; i < input_total; ++i) input[i] = NAN;
    for (size_t i = 0; i < output_total; ++i) output[i] = NAN;
    if (conv2d_pack_chw16(cin, h, w, chw, logical, input + prefix, shape.input_count) ||
        conv2d_pack_oihw(spec, weights, weights_count, packed, packed_count)) exit(2);
    for (int oc = 0; oc < cout; ++oc)
        for (int ic = 0; ic < physical_c; ++ic)
            for (int tap = 0; tap < k * k; ++tap) {
                size_t index = (((size_t)(oc / 16) * (physical_c / 16) + ic / 16) *
                               (k * k) + tap) * 256 + (ic % 16) * 16 + oc % 16;
                float expected = ic < cin ? weights[((size_t)oc * cin + ic) * k * k + tap] : 0;
                if (packed[index] != expected) exit(2);
            }
    for (size_t i = 0; i < weights_count; ++i) weights[i] = sample(i + 131);
    if (conv2d_pack_oihw(spec, weights, weights_count, packed, packed_count)) exit(2);
    for (int i = cin; i < physical_c; ++i)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                if (input[prefix + tensor_index(i, y, x, h, w)] != 0) exit(2);
    memcpy(snapshot, input, input_total * sizeof(float));

    float *src = input + prefix;
    float *dst = output + out_guard;
    if (conv2d_forward(spec, h, w, src, shape.input_count, packed, packed_count,
                       dst, shape.output_count - 1) != MEMORY_CAPACITY ||
        conv2d_forward(spec, h, w, src, shape.input_count, packed, packed_count,
                       src, shape.output_count) != MEMORY_OVERLAP ||
        conv2d_forward(spec, h, w, src + 1, shape.input_count, packed, packed_count,
                       dst, shape.output_count) != MEMORY_BAD_ARGUMENT)
        exit(2);
    for (size_t i = 0; i < output_total; ++i) if (!isnan(output[i])) exit(2);
    if (conv2d_forward(spec, h, w, src, shape.input_count, packed, packed_count,
                      dst, shape.output_count)) exit(2);

    double max_abs = 0.0, max_rel = 0.0;
    size_t violations = 0, nonfinite = 0;
    for (int y = 0; y < shape.height; ++y)
        for (int x = 0; x < shape.width; ++x)
            for (int oc = 0; oc < cout; ++oc) {
                double expected = 0.0;
                for (int ic = 0; ic < cin; ++ic)
                    for (int ky = 0; ky < k; ++ky)
                        for (int kx = 0; kx < k; ++kx) {
                            int iy = y * stride + ky - k / 2, ix = x * stride + kx - k / 2;
                            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                            float in = chw[((size_t)ic * h + iy) * w + ix];
                            float weight = weights[(((size_t)oc * cin + ic) * k + ky) * k + kx];
                            expected += (double)in * weight;
                        }
                float result = dst[tensor_index(oc, y, x, shape.height, shape.width)];
                double error = fabs(result - expected);
                max_abs = fmax(max_abs, error);
                if (fabs(expected) > 1e-5) max_rel = fmax(max_rel, error / fabs(expected));
                nonfinite += !isfinite(result);
                violations += !(error <= 2e-5 + 2e-5 * fabs(expected));
            }
    printf("conv k=%d s=%d %d->%d %dx%d max_abs=%.3g max_rel=%.3g violations=%zu nonfinite=%zu\n",
           k, stride, cin, cout, h, w, max_abs, max_rel, violations, nonfinite);
    if (memcmp(snapshot, input, input_total * sizeof(float))) exit(2);
    for (size_t i = 0; i < out_guard; ++i)
        if (!isnan(output[i]) || !isnan(dst[shape.output_count + i])) exit(2);
    free(chw);
    _mm_free(packed);
    free(weights);
    _mm_free(output);
    free(snapshot);
    _mm_free(input);
    return violations || nonfinite;
}

int main(void)
{
    conv2d_extent extent;
    if (conv2d_output_shape((conv2d_spec){16, 16, 1, 1}, 8, 8, &extent) != MEMORY_BAD_ARGUMENT ||
        conv2d_output_shape((conv2d_spec){16, 32, 1, 1}, 8, 6, &extent) != MEMORY_BAD_ARGUMENT ||
        conv2d_output_shape((conv2d_spec){16, 32, 3, 1}, 8, 4, &extent) != MEMORY_BAD_ARGUMENT)
        return 1;
    return check_case((conv2d_spec){32, 64, 1, 1}, 8, 8) |
           check_case((conv2d_spec){16, 32, 1, 1}, 2, 2) |
           check_case((conv2d_spec){32, 64, 3, 1}, 8, 10) |
           check_case((conv2d_spec){16, 32, 3, 1}, 10, 8) |
           check_case((conv2d_spec){3, 32, 3, 2}, 20, 16) |
           check_case((conv2d_spec){3, 32, 3, 2}, 15, 19);
}
