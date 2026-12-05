#define FASTCODE_CONV2D_IMPLEMENTATION
#include "conv2D_newest.h"
#include "conv_internal.h"
#include "memory_kernels_internal.h"

static int valid_input_channels(int channels, int block)
{
    return channels == 3 || (channels > 0 && channels % block == 0);
}

static int valid_spec(conv2d_spec spec, int block)
{
    return valid_input_channels(spec.input_channels, block) &&
           spec.output_channels > 0 && spec.output_channels % 32 == 0 &&
           ((spec.kernel_size == 1 && spec.stride == 1) ||
            (spec.kernel_size == 3 && (spec.stride == 1 || spec.stride == 2)));
}

static size_t tensor_count(int h, int w, int c)
{
    size_t spatial, count;
    if (h <= 0 || w <= 0 ||
        !memory_mul((size_t)h, (size_t)w, &spatial) ||
        !memory_mul(spatial, (size_t)c, &count) ||
        count > (size_t)PTRDIFF_MAX / sizeof(float))
        return 0;
    return count;
}

static size_t packed_count(conv2d_spec spec, int block)
{
    if (!valid_spec(spec, block)) return 0;
    int physical_c = spec.input_channels == 3 ? block : spec.input_channels;
    return tensor_count(spec.kernel_size * spec.kernel_size,
                        spec.output_channels, physical_c);
}

size_t conv2d_packed_count(conv2d_spec spec)
{
    return packed_count(spec, 16);
}

size_t conv_layer_packed_count(conv2d_spec spec)
{
    return packed_count(spec, FASTCODE_ACTIVATION_BLOCK);
}

static int output_shape(conv2d_spec spec, int height, int width, conv2d_extent *out, int block)
{
    if (!out || !valid_spec(spec, block) || height <= 0 || width <= 0)
        return MEMORY_BAD_ARGUMENT;
    conv2d_extent extent;
    extent.height = (height - 1) / spec.stride + 1;
    extent.width = (width - 1) / spec.stride + 1;
    int physical_c = spec.input_channels == 3 ? block : spec.input_channels;
    extent.input_count = tensor_count(height, width, physical_c);
    extent.output_count = tensor_count(extent.height, extent.width, spec.output_channels);
    if (!extent.input_count || !extent.output_count || !packed_count(spec, block))
        return MEMORY_OVERFLOW;
    /* A complete first 3x3 tile handles the left edge. The nonempty
     * 2/4-pixel tail handles the right edge, including odd stride-2 inputs. */
    if ((spec.kernel_size == 1 && (extent.output_count / spec.output_channels) % 6 != 4) ||
        (spec.kernel_size == 3 && (extent.width < 6 ||
          (extent.width % 6 != 2 && extent.width % 6 != 4))))
        return MEMORY_BAD_ARGUMENT;
    *out = extent;
    return MEMORY_OK;
}

int conv2d_output_shape(conv2d_spec spec, int height, int width, conv2d_extent *out)
{
    return output_shape(spec, height, width, out, 16);
}

int conv_layer_output_shape(conv2d_spec spec, int height, int width, conv2d_extent *out)
{
    return output_shape(spec, height, width, out, FASTCODE_ACTIVATION_BLOCK);
}

int conv2d_check_spans(const float *source, size_t source_count, size_t needed_source,
                       const float *dest, size_t dest_count, size_t needed_dest,
                       size_t source_alignment)
{
    size_t source_bytes, dest_bytes;
    if (!source || !dest || (uintptr_t)source % source_alignment || (uintptr_t)dest % 64)
        return MEMORY_BAD_ARGUMENT;
    if (source_count < needed_source || dest_count < needed_dest) return MEMORY_CAPACITY;
    if (!memory_span(source, needed_source, &source_bytes) ||
        !memory_span(dest, needed_dest, &dest_bytes))
        return MEMORY_OVERFLOW;
    if (memory_overlap(source, source_bytes, dest, dest_bytes)) return MEMORY_OVERLAP;
    return MEMORY_OK;
}

static int pack_activation(int channels, int height, int width,
                     const float *chw, size_t chw_count, float *packed, size_t packed_count, int block_width)
{
    if (!valid_input_channels(channels, block_width) || height <= 0 || width <= 0)
        return MEMORY_BAD_ARGUMENT;
    int physical_c = channels == 3 ? block_width : channels;
    size_t logical = tensor_count(height, width, channels);
    size_t physical = tensor_count(height, width, physical_c);
    if (!logical || !physical) return MEMORY_OVERFLOW;
    int status = conv2d_check_spans(chw, chw_count, logical, packed, packed_count, physical, sizeof(float));
    if (status) return status;
    size_t spatial = logical / channels;
    for (int block = 0; block < physical_c; block += block_width)
        for (size_t p = 0; p < spatial; ++p)
            for (int lane = 0; lane < block_width; ++lane) {
                int c = block + lane;
                packed[(size_t)block * spatial + p * block_width + lane] =
                    c < channels ? chw[(size_t)c * spatial + p] : 0.0f;
            }
    return MEMORY_OK;
}

int conv2d_pack_chw16(int channels, int height, int width, const float *chw,
                     size_t chw_count, float *packed, size_t packed_count)
{
    return pack_activation(channels, height, width, chw, chw_count, packed, packed_count, 16);
}

int conv2d_pack_chw32(int channels, int height, int width, const float *chw,
                     size_t chw_count, float *packed, size_t packed_count)
{
    return pack_activation(channels, height, width, chw, chw_count, packed, packed_count, 32);
}

static int pack_oihw(conv2d_spec spec, const float *oihw, size_t oihw_count,
                     float *packed, size_t capacity, int output_block, int activation_block)
{
    if (!valid_spec(spec, activation_block)) return MEMORY_BAD_ARGUMENT;
    size_t required = packed_count(spec, activation_block);
    if (!required) return MEMORY_OVERFLOW;
    int physical_c = spec.input_channels == 3 ? activation_block : spec.input_channels;
    size_t logical = required / physical_c * spec.input_channels;
    int status = conv2d_check_spans(oihw, oihw_count, logical, packed, capacity, required, sizeof(float));
    if (status) return status;
    int taps = spec.kernel_size * spec.kernel_size;
    for (int ob = 0; ob < spec.output_channels; ob += output_block)
        for (int ib = 0; ib < physical_c; ib += 16)
            for (int tap = 0; tap < taps; ++tap)
                for (int il = 0; il < 16; ++il)
                    for (int ol = 0; ol < output_block; ++ol) {
                        int ic = ib + il;
                        size_t oc = (size_t)ob + ol;
                        *packed++ = ic < spec.input_channels ?
                            oihw[(oc * spec.input_channels + ic) * taps + tap] : 0.0f;
                    }
    return MEMORY_OK;
}

int conv2d_pack_oihw(conv2d_spec spec, const float *oihw, size_t oihw_count,
                    float *packed, size_t packed_count)
{
    return pack_oihw(spec, oihw, oihw_count, packed, packed_count, 16, 16);
}

int conv2d_pack_paired_oihw(conv2d_spec spec, const float *oihw, size_t oihw_count,
                            float *packed, size_t packed_count)
{
    return pack_oihw(spec, oihw, oihw_count, packed, packed_count, 32, FASTCODE_ACTIVATION_BLOCK);
}

int conv2d_forward(conv2d_spec spec, int height, int width,
                   const float *input, size_t input_count,
                   const float *packed, size_t packed_count,
                   float *output, size_t output_count)
{
    conv2d_extent extent;
    int status = conv2d_output_shape(spec, height, width, &extent);
    if (status) return status;
    size_t required = conv2d_packed_count(spec);
    status = conv2d_check_spans(input, input_count, extent.input_count,
                                output, output_count, extent.output_count, 64);
    if (status) return status;
    status = conv2d_check_spans(packed, packed_count, required,
                                output, output_count, extent.output_count, 64);
    if (status) return status;
    int physical_c = spec.input_channels == 3 ? 16 : spec.input_channels;
    if (spec.kernel_size == 1)
        conv_1x1_chwc_yolo_flat_6x32(input, height, width, physical_c,
                                     packed, spec.output_channels, output);
    else
        conv_3x3_chwc_yolo_tail_6x32(input, height, width, physical_c,
                                     packed, spec.output_channels, spec.stride, output);
    return MEMORY_OK;
}
