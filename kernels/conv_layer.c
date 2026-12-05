#include "conv_internal.h"
#if FASTCODE_ACTIVATION_BLOCK == 32
#include "fused_conv.h"
#else
#include "fused_conv2d_bn_threaded_L1.h"
#include "silu.h"
#endif

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

int conv_layer_channel_block(void)
{
    return FASTCODE_ACTIVATION_BLOCK;
}

size_t conv_layer_param_count(conv2d_spec spec)
{
    size_t packed_count = conv_layer_packed_count(spec);
    if (!packed_count) return 0;
    size_t channels = (size_t)spec.output_channels;
    if (packed_count > (size_t)PTRDIFF_MAX / sizeof(float) - 2 * channels) return 0;
    return packed_count + 2 * channels;
}

static int prepare(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                   const float *weights, size_t weights_count, const float *bias, size_t bias_count,
                   const conv_batchnorm *bn, const float *affine_scale)
{
    size_t packed_count = conv_layer_packed_count(spec);
    if (!layer || layer->params || !weights || !packed_count ||
        (activation != CONV_IDENTITY && activation != CONV_SILU) ||
        (FASTCODE_ACTIVATION_BLOCK == 32 && activation != CONV_SILU))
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
    size_t param_count = conv_layer_param_count(spec);
    if (!param_count) return MEMORY_OVERFLOW;

    float *params = _mm_malloc(param_count * sizeof(float), 64);
    if (!params) return CONV_ALLOCATION_FAILED;
    float *shifts = params + packed_count;
    float *scales = shifts + channels;
    int status = MEMORY_OK;
    for (size_t c = 0; c < channels; ++c) {
        float scale = affine_scale ? affine_scale[c] : 1.0f;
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
        shifts[c] = offset;
        scales[c] = scale;
        for (size_t k = 0; k < channel_weights; ++k) {
            size_t i = c * channel_weights + k;
            float w = weights[i] * scale;
            if (!isfinite(w)) {
                status = MEMORY_BAD_ARGUMENT;
                break;
            }
        }
        if (status) break;
    }
    if (!status)
        status = conv2d_pack_paired_oihw(spec, weights, logical_count, params, packed_count);
    if (status) {
        _mm_free(params);
        return status;
    }
    *layer = (conv_layer){spec, activation, params};
    return MEMORY_OK;
}

int conv_layer_prepare(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                       const float *weights, size_t weights_count,
                       const float *bias, size_t bias_count, const conv_batchnorm *bn)
{
    return prepare(layer, spec, activation, weights, weights_count, bias, bias_count, bn, NULL);
}

int conv_layer_prepare_affine(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                               const float *weights, size_t weights_count,
                               const float *shift, const float *scale, size_t channels)
{
    return prepare(layer, spec, activation, weights, weights_count, shift, channels, NULL, scale);
}

int conv_layer_forward(const conv_layer *layer, int height, int width,
                       const float *input, size_t input_count, float *output, size_t output_count)
{
    if (!layer || !layer->params) return MEMORY_BAD_ARGUMENT;
    conv2d_extent extent;
    int status = conv_layer_output_shape(layer->spec, height, width, &extent);
    if (status) return status;
    conv2d_spec spec = layer->spec;
    size_t param_count = conv_layer_param_count(spec);
    if (!param_count) return MEMORY_OVERFLOW;
    status = conv2d_check_spans(input, input_count, extent.input_count,
                                output, output_count, extent.output_count, 64);
    if (status) return status;
    status = conv2d_check_spans(layer->params, param_count, param_count,
                                output, output_count, extent.output_count, 64);
    if (status) return status;
    const float *shift = layer->params + conv_layer_packed_count(spec);
    const float *scale = shift + spec.output_channels;
    int physical_c = spec.input_channels == 3 ? FASTCODE_ACTIVATION_BLOCK : spec.input_channels;
#if FASTCODE_ACTIVATION_BLOCK == 32
    if (layer->activation != CONV_SILU) return MEMORY_BAD_ARGUMENT;
    if (spec.kernel_size == 1)
        fused_conv_1x1_kernel_chw32(input, height, width, physical_c, layer->params,
                                  scale, shift, spec.output_channels, output, 0);
    else
        fused_conv_3x3_kernel_chw32(input, height, width, physical_c, layer->params,
                                  scale, shift, spec.output_channels, spec.stride, output, 0);
#else
    if (spec.kernel_size == 1)
        conv_1x1_bn_stride1_chwc_yolov8l_flat_6x32_omp(input, height, width, physical_c,
            layer->params, scale, shift, spec.output_channels, output, 0);
    else
        conv_3x3_bn(input, height, width, physical_c, layer->params, scale, shift,
            spec.output_channels, spec.stride, output, 0);
    if (layer->activation == CONV_SILU) silu_f32(output, output, extent.output_count);
#endif
    return MEMORY_OK;
}

void conv_layer_destroy(conv_layer *layer)
{
    if (layer) {
        _mm_free(layer->params);
        *layer = (conv_layer){0};
    }
}
