#include "yolov8s_blocks.h"

#include "conv_internal.h"
#include "maxpool.h"
#include "memory_kernels_internal.h"
#include "residual_add.h"
#include "universal_concat.h"

#include <limits.h>

static int valid_mode(yolov8s_mode mode)
{
    return mode == YOLOV8S_BASELINE || mode == YOLOV8S_DIRECT;
}

static size_t scratch_floats(int side, int hidden, int regions)
{
    size_t spatial, region, count;
    if (side <= 0 || hidden <= 0 || hidden % 32 ||
        !memory_mul((size_t)side, (size_t)side, &spatial) ||
        !memory_mul(spatial, (size_t)hidden, &region) ||
        !memory_mul(region, (size_t)regions, &count) ||
        count > (size_t)PTRDIFF_MAX / sizeof(float))
        return 0;
    return count;
}

size_t yolov8s_c2f_scratch_floats(int side, int hidden, int depth, yolov8s_mode mode)
{
    if (!valid_mode(mode) || depth < 1 || depth > 2 || hidden > INT_MAX / (2 + depth))
        return 0;
    return scratch_floats(side, hidden, mode == YOLOV8S_DIRECT ? 3 + depth : 7 + 2 * depth);
}

size_t yolov8s_sppf_scratch_floats(int side, int hidden, yolov8s_mode mode)
{
    /* The largest row offset in a 5x5 pool tile is 8 * side * FASTCODE_ACTIVATION_BLOCK. */
    if (!valid_mode(mode) || side > INT_MAX / (8 * FASTCODE_ACTIVATION_BLOCK) || hidden > INT_MAX / 4)
        return 0;
    return scratch_floats(side, hidden, mode == YOLOV8S_DIRECT ? 4 : 8);
}

typedef struct {
    const float *data;
    size_t capacity;
    size_t used;
} block_buffer;

static int check_buffers(const block_buffer buffers[3], const conv_layer *layers, int layer_count)
{
    /* All offsets derive from the checked scratch size. A region contains
     * whole channel blocks, so its start has the same alignment as scratch. */
    size_t bytes[3];
    for (int i = 0; i < 3; ++i) {
        if (!buffers[i].data || (uintptr_t)buffers[i].data % 64) return MEMORY_BAD_ARGUMENT;
        if (buffers[i].capacity < buffers[i].used) return MEMORY_CAPACITY;
        if (!memory_span(buffers[i].data, buffers[i].used, bytes + i)) return MEMORY_OVERFLOW;
        for (int j = 0; j < i; ++j)
            if (memory_overlap(buffers[i].data, bytes[i], buffers[j].data, bytes[j]))
                return MEMORY_OVERLAP;
    }

    /* Check both write spans against all parameters before running any layer. */
    size_t layers_bytes = (size_t)layer_count * sizeof(*layers);
    for (int i = 1; i < 3; ++i)
        if (memory_overlap(buffers[i].data, bytes[i], layers, layers_bytes)) return MEMORY_OVERLAP;
    for (int j = 0; j < layer_count; ++j) {
        const conv_layer *layer = layers + j;
        const size_t param_count = conv_layer_param_count(layer->spec);
        size_t params_bytes;
        if (!layer->params || (uintptr_t)layer->params % 64) return MEMORY_BAD_ARGUMENT;
        if (!param_count || !memory_span(layer->params, param_count, &params_bytes))
            return MEMORY_OVERFLOW;
        for (int i = 1; i < 3; ++i)
            if (memory_overlap(buffers[i].data, bytes[i], layer->params, params_bytes))
                return MEMORY_OVERLAP;
    }
    return MEMORY_OK;
}

static int layer_shape(const conv_layer *layer, int side, int input_channels,
                       int output_channels, int kernel, conv2d_extent *extent)
{
    conv2d_spec spec = layer->spec;
    if (spec.input_channels != input_channels || spec.output_channels != output_channels ||
        spec.kernel_size != kernel || spec.stride != 1 ||
        (layer->activation != CONV_IDENTITY && layer->activation != CONV_SILU))
        return MEMORY_BAD_ARGUMENT;
    return conv_layer_output_shape(spec, side, side, extent);
}

static int concat_regions(const float *regions, size_t count, int region_count,
                          int hidden, int side, float *output)
{
    universal_concat_view inputs[4];
    for (int i = 0; i < region_count; ++i)
        inputs[i] = (universal_concat_view){regions + (size_t)i * count, (size_t)hidden, count};
    return universal_concat_f32(inputs, (size_t)region_count, output,
                                count * region_count, 1, (size_t)side, (size_t)side);
}

int yolov8s_c2f_forward(const conv_layer *layers, int depth, int shortcut, int side,
                        yolov8s_mode mode, const float *input, size_t input_count,
                        float *output, size_t output_count, float *scratch, size_t scratch_count)
{
    if (!layers || !valid_mode(mode) || depth < 1 || depth > 2 ||
        (shortcut != 0 && shortcut != 1) || side <= 0)
        return MEMORY_BAD_ARGUMENT;

    const int hidden = layers[0].spec.output_channels / 2;
    const int regions = 2 + depth;
    const conv_layer *final = layers + 1 + 2 * depth;
    if (hidden <= 0 || hidden % 32 || hidden > INT_MAX / regions) return MEMORY_BAD_ARGUMENT;

    conv2d_extent first_extent, final_extent, inner_extent;
    int status = layer_shape(layers, side, layers[0].spec.input_channels, 2 * hidden, 1, &first_extent);
    if (status) return status;
    for (const conv_layer *inner = layers + 1; inner < final; ++inner) {
        status = layer_shape(inner, side, hidden, hidden, 3, &inner_extent);
        if (status) return status;
    }
    status = layer_shape(final, side, regions * hidden, final->spec.output_channels, 1, &final_extent);
    if (status) return status;

    const size_t count = first_extent.output_count / 2;
    const size_t required_scratch = yolov8s_c2f_scratch_floats(side, hidden, depth, mode);
    if (!required_scratch) return MEMORY_OVERFLOW;
    const block_buffer buffers[] = {{input, input_count, first_extent.input_count},
                                    {output, output_count, final_extent.output_count},
                                    {scratch, scratch_count, required_scratch}};
    status = check_buffers(buffers, layers, 2 + 2 * depth);
    if (status) return status;

    float *slices = mode == YOLOV8S_DIRECT ? scratch : scratch + 2 * count;
    float *temporary = slices + regions * count;
    status = conv_layer_forward(layers, side, side, input, first_extent.input_count,
                                scratch, 2 * count);
    if (status) return status;
    if (mode == YOLOV8S_BASELINE) {
        int width = memory_width(count <= 32768 / (2 * sizeof(float)));
        memory_copy(slices, scratch, count, width);
        memory_copy(slices + count, scratch + count, count, width);
    }

    const float *previous = slices + count;
    for (int i = 0; i < depth; ++i) {
        float *next = slices + (2 + i) * count;
        const conv_layer *bottleneck = layers + 1 + 2 * i;
        status = conv_layer_forward(bottleneck, side, side, previous, count, temporary, count);
        if (status) return status;
        status = conv_layer_forward(bottleneck + 1, side, side, temporary, count, next, count);
        if (status) return status;
        if (shortcut) {
            status = residual_add(next, count, next, count, previous, count,
                                  (size_t)side, (size_t)side, (size_t)hidden);
            if (status) return status;
        }
        previous = next;
    }

    const float *joined = slices;
    if (mode == YOLOV8S_BASELINE) {
        float *concatenated = temporary + count;
        status = concat_regions(slices, count, regions, hidden, side, concatenated);
        if (status) return status;
        joined = concatenated;
    }
    return conv_layer_forward(final, side, side, joined, regions * count,
                              output, final_extent.output_count);
}

int yolov8s_sppf_forward(const conv_layer *layers, int side, yolov8s_mode mode,
                         const float *input, size_t input_count, float *output, size_t output_count,
                         float *scratch, size_t scratch_count, yolov8s_trace trace, void *context)
{
    if (!layers || !valid_mode(mode) || side <= 0) return MEMORY_BAD_ARGUMENT;
    const int hidden = layers[0].spec.output_channels;
    if (hidden <= 0 || hidden % 32 || hidden > INT_MAX / 4) return MEMORY_BAD_ARGUMENT;

    conv2d_extent first_extent, final_extent;
    int status = layer_shape(layers, side, layers[0].spec.input_channels, hidden, 1, &first_extent);
    if (status) return status;
    status = layer_shape(layers + 1, side, 4 * hidden, layers[1].spec.output_channels, 1, &final_extent);
    if (status) return status;

    const size_t count = first_extent.output_count;
    const size_t required_scratch = yolov8s_sppf_scratch_floats(side, hidden, mode);
    if (!required_scratch) return MEMORY_OVERFLOW;
    const block_buffer buffers[] = {{input, input_count, first_extent.input_count},
                                    {output, output_count, final_extent.output_count},
                                    {scratch, scratch_count, required_scratch}};
    status = check_buffers(buffers, layers, 2);
    if (status) return status;

    status = conv_layer_forward(layers, side, side, input, first_extent.input_count, scratch, count);
    if (status) return status;
    if (trace) trace(context, 0, (yolov8s_feature){scratch, count, hidden, side});
    for (int i = 1; i < 4; ++i) {
        float *region = scratch + i * count;
        status = yolov8s_sppf_pool(region - count, region, side, hidden);
        if (status) return status;
        if (trace) trace(context, i, (yolov8s_feature){region, count, hidden, side});
    }

    const float *joined = scratch;
    if (mode == YOLOV8S_BASELINE) {
        float *concatenated = scratch + 4 * count;
        status = concat_regions(scratch, count, 4, hidden, side, concatenated);
        if (status) return status;
        joined = concatenated;
    }
    return conv_layer_forward(layers + 1, side, side, joined, 4 * count,
                              output, final_extent.output_count);
}
