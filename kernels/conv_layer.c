#include "conv_layer.h"
#include "silu.h"
#include "memory_kernels_internal.h"

#include <immintrin.h>
#include <math.h>
#include <stdlib.h>

int conv_layer_prepare(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                       const float *weights, size_t weights_count,
                       const float *bias, size_t bias_count, const conv_batchnorm *bn)
{
    size_t packed_count = conv2d_packed_count(spec);
    if (!layer || layer->params || !weights || !packed_count ||
        (activation != CONV_IDENTITY && activation != CONV_SILU))
        return MEMORY_BAD_ARGUMENT;
    size_t channels = (size_t)spec.output_channels;
    size_t channel_weights = (size_t)spec.input_channels * spec.kernel_size * spec.kernel_size;
    size_t logical_count = channels * channel_weights;
    if (weights_count < logical_count || (bias && bias_count < channels) ||
        (bn && bn->count < channels))
        return MEMORY_CAPACITY;
    if ((!bias && bias_count) ||
        (bn && (!bn->mean || !bn->variance || !bn->gamma || !bn->beta ||
                !isfinite(bn->epsilon) || bn->epsilon < 0.0f)))
        return MEMORY_BAD_ARGUMENT;
    if (packed_count > (size_t)PTRDIFF_MAX / sizeof(float) - channels)
        return MEMORY_OVERFLOW;

    float *params = _mm_malloc((packed_count + channels) * sizeof(float), 64);
    float *folded = bn ? malloc(logical_count * sizeof(float)) : NULL;
    if (!params || (bn && !folded)) {
        _mm_free(params);
        free(folded);
        return CONV_ALLOCATION_FAILED;
    }
    int status = MEMORY_OK;
    for (size_t c = 0; c < channels; ++c) {
        float scale = 1.0f;
        float offset = bias ? bias[c] : 0.0f;
        if (bn) {
            float variance = bn->variance[c];
            float denominator = variance + bn->epsilon;
            if (variance < 0.0f || denominator <= 0.0f || !isfinite(denominator)) {
                status = MEMORY_BAD_ARGUMENT;
                break;
            }
            scale = bn->gamma[c] / sqrtf(denominator);
            offset = bn->beta[c] + scale * (offset - bn->mean[c]);
        }
        if (!isfinite(scale) || !isfinite(offset)) {
            status = MEMORY_BAD_ARGUMENT;
            break;
        }
        params[packed_count + c] = offset;
        for (size_t k = 0; k < channel_weights; ++k) {
            size_t i = c * channel_weights + k;
            float w = weights[i] * scale;
            if (!isfinite(w)) {
                status = MEMORY_BAD_ARGUMENT;
                break;
            }
            if (folded) folded[i] = w;
        }
        if (status) break;
    }
    if (!status)
        status = conv2d_pack_oihw(spec, folded ? folded : weights, logical_count,
                                  params, packed_count);
    free(folded);
    if (status) {
        _mm_free(params);
        return status;
    }
    *layer = (conv_layer){spec, activation, params};
    return MEMORY_OK;
}

int conv_layer_forward(const conv_layer *layer, int height, int width,
                       const float *input, size_t input_count, float *output, size_t output_count)
{
    if (!layer || !layer->params) return MEMORY_BAD_ARGUMENT;
    conv2d_extent extent;
    int status = conv2d_output_shape(layer->spec, height, width, &extent);
    if (status) return status;
    size_t packed_count = conv2d_packed_count(layer->spec);
    const float *bias = layer->params + packed_count;
    size_t output_bytes, param_bytes;
    if (!output || !memory_span(output, extent.output_count, &output_bytes) ||
        !memory_span(layer->params, packed_count + layer->spec.output_channels, &param_bytes))
        return MEMORY_BAD_ARGUMENT;
    if (memory_overlap(output, output_bytes, layer->params, param_bytes))
        return MEMORY_OVERLAP;
    status = conv2d_forward(layer->spec, height, width, input, input_count,
                             layer->params, packed_count, output, output_count);
    if (status) return status;
    size_t spatial = (size_t)extent.height * extent.width;
    for (int block = 0; block < layer->spec.output_channels; block += 16) {
        float *dst = output + block * spatial;
        for (size_t p = 0; p < spatial; ++p)
            for (int lane = 0; lane < 16; ++lane)
                dst[p * 16 + lane] += bias[block + lane];
    }
    if (layer->activation == CONV_SILU) silu_f32(output, output, extent.output_count);
    return MEMORY_OK;
}

void conv_layer_destroy(conv_layer *layer)
{
    if (layer) {
        _mm_free(layer->params);
        *layer = (conv_layer){0};
    }
}
