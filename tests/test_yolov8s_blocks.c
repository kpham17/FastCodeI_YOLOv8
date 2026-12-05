#include "yolov8s_blocks.h"

#include <immintrin.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition); \
        exit(1); \
    } \
} while (0)

enum { HIDDEN = 32 };
static const conv_activation projected_activation =
    FASTCODE_ACTIVATION_BLOCK == 32 ? CONV_SILU : CONV_IDENTITY;

static float *allocate(size_t count)
{
    float *data = _mm_malloc(count * sizeof(*data), 64);
    CHECK(data);
    return data;
}

/* Map output c to input c modulo HIDDEN. Collapsing mappings sum all
 * input groups with distinct coefficients so region order is observable. */
static void prepare(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                    float gain, float offset, float second_half_offset, int collapse)
{
    size_t taps = (size_t)spec.kernel_size * spec.kernel_size;
    size_t weights_count = (size_t)spec.input_channels * spec.output_channels * taps;
    float *weights = calloc(weights_count, sizeof(*weights));
    float *bias = malloc((size_t)spec.output_channels * sizeof(*bias));
    CHECK(weights && bias);
    for (int c = 0; c < spec.output_channels; ++c) {
        size_t weight_base = (size_t)c * spec.input_channels * taps + taps / 2;
        bias[c] = offset + (c >= HIDDEN ? second_half_offset : 0.0f);
        if (collapse) {
            for (int ic = c % HIDDEN; ic < spec.input_channels; ic += HIDDEN)
                weights[weight_base + (size_t)ic * taps] = (float)(1 + ic / HIDDEN) / 4.0f;
        } else {
            weights[weight_base + (size_t)(c % HIDDEN) * taps] = gain;
        }
    }
    CHECK(conv_layer_prepare(layer, spec, activation, weights, weights_count,
                             bias, spec.output_channels, NULL) == MEMORY_OK);
    free(bias);
    free(weights);
}

static float reference_silu(float value)
{
    return (float)((double)value / (1.0 + exp(-(double)value)));
}

static float project(float value)
{
    return projected_activation == CONV_SILU ? reference_silu(value) : value;
}

static void check_c2f(int depth, int shortcut)
{
    const int side = 8;
    const size_t count = HIDDEN * side * side;
    float *input = allocate(count);
    float *baseline = allocate(count);
    float *direct = allocate(count);
    conv_layer layers[6] = {0};
    prepare(layers, (conv2d_spec){HIDDEN, HIDDEN * 2, 1, 1}, CONV_SILU,
            1.0f, -0.125f, 0.25f, 0);
    for (int i = 0; i < depth; ++i) {
        prepare(layers + 1 + 2 * i, (conv2d_spec){HIDDEN, HIDDEN, 3, 1}, CONV_SILU,
                0.5f, 0.125f, 0.0f, 0);
        prepare(layers + 2 + 2 * i, (conv2d_spec){HIDDEN, HIDDEN, 3, 1}, CONV_SILU,
                -0.75f, -0.125f, 0.0f, 0);
    }
    prepare(layers + 1 + 2 * depth, (conv2d_spec){HIDDEN * (2 + depth), HIDDEN, 1, 1},
            projected_activation, 0.0f, 0.0f, 0.0f, 1);

    for (size_t i = 0; i < count; ++i) input[i] = (float)((int)(i % 89) - 44) / 64.0f;
    size_t direct_count = yolov8s_c2f_scratch_floats(side, HIDDEN, depth, YOLOV8S_DIRECT);
    size_t baseline_count = yolov8s_c2f_scratch_floats(side, HIDDEN, depth, YOLOV8S_BASELINE);
    CHECK(direct_count == (size_t)(3 + depth) * count);
    CHECK(baseline_count == (size_t)(7 + 2 * depth) * count);
    float *scratch = allocate(baseline_count);

    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_BASELINE,
                              input, count, baseline, count, scratch, baseline_count) == MEMORY_OK);
    _mm_free(scratch);
    scratch = allocate(direct_count);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, direct, count, scratch, direct_count) == MEMORY_OK);
    CHECK(memcmp(direct, baseline, count * sizeof(float)) == 0);
    for (size_t i = 0; i < count; ++i) {
        float previous = reference_silu(input[i] + 0.125f);
        float expected = reference_silu(input[i] - 0.125f) / 4.0f + previous / 2.0f;
        for (int j = 0; j < depth; ++j) {
            float v = reference_silu(0.5f * previous + 0.125f);
            v = reference_silu(-0.75f * v - 0.125f);
            previous = shortcut ? v + previous : v;
            expected += previous * ((float)(j + 3) / 4.0f);
        }
        CHECK(fabsf(direct[i] - project(expected)) <= 1e-6f);
    }

    memset(direct, 0, count * sizeof(*direct));
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count - 1, direct, count, scratch, direct_count) == MEMORY_CAPACITY);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, direct, count - 1, scratch, direct_count) == MEMORY_CAPACITY);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, direct, count, scratch, direct_count - 1) == MEMORY_CAPACITY);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input + 1, count - 1, direct, count, scratch, direct_count) == MEMORY_BAD_ARGUMENT);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, input, count, scratch, direct_count) == MEMORY_OVERLAP);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, scratch + 16, count, scratch, direct_count) == MEMORY_OVERLAP);
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              scratch, count, direct, count, scratch, direct_count) == MEMORY_OVERLAP);
    conv2d_spec final_spec = layers[1 + 2 * depth].spec;
    layers[1 + 2 * depth].spec.input_channels -= HIDDEN;
    CHECK(yolov8s_c2f_forward(layers, depth, shortcut, side, YOLOV8S_DIRECT,
                              input, count, direct, count, scratch, direct_count) == MEMORY_BAD_ARGUMENT);
    layers[1 + 2 * depth].spec = final_spec;
    for (size_t i = 0; i < count; ++i) CHECK(direct[i] == 0.0f);

    for (int i = 0; i < 2 + 2 * depth; ++i) conv_layer_destroy(layers + i);
    _mm_free(scratch);
    _mm_free(direct);
    _mm_free(baseline);
    _mm_free(input);
}

typedef struct {
    const float *expected;
    size_t count;
    int side;
    int stages_seen;
} pool_trace;

static void check_trace(void *context, int index, yolov8s_feature view)
{
    pool_trace *trace = context;
    CHECK(index == trace->stages_seen && index < 4);
    CHECK(view.channels == HIDDEN && view.side == trace->side && view.count == trace->count);
    const float *expected = trace->expected + (size_t)index * view.count;
    if (projected_activation == CONV_IDENTITY) {
        CHECK(memcmp(view.data, expected, view.count * sizeof(float)) == 0);
    } else {
        for (size_t i = 0; i < view.count; ++i)
            CHECK(fabsf(view.data[i] - expected[i]) <= 1e-6f);
    }
    ++trace->stages_seen;
}

static void check_sppf(int side)
{
    const size_t count = HIDDEN * side * side;
    conv_layer layers[2] = {0};
    prepare(layers, (conv2d_spec){HIDDEN, HIDDEN, 1, 1}, projected_activation,
            1.0f, 0.0f, 0.0f, 0);
    prepare(layers + 1, (conv2d_spec){HIDDEN * 4, HIDDEN, 1, 1}, projected_activation,
            0.0f, 0.0f, 0.0f, 1);
    float *input = allocate(count);
    float *expected = allocate(4 * count);
    float *output = allocate(count);
    for (size_t i = 0; i < count; ++i)
        input[i] = projected_activation == CONV_SILU ? 0.125f + (float)(i / 32) / (float)count
                                                     : (float)(i / 16) - (float)count;
    /* Each pool extends the strictly increasing spatial gradient by two
     * positions along both axes, stopping at the edge. */
    for (int stage = 0; stage < 4; ++stage) {
        for (int c = 0; c < HIDDEN; ++c) {
            for (int y = 0; y < side; ++y) {
                int row = y + 2 * stage < side ? y + 2 * stage : side - 1;
                for (int x = 0; x < side; ++x) {
                    int column = x + 2 * stage < side ? x + 2 * stage : side - 1;
                    expected[(size_t)stage * count + tensor_index(c, y, x, side, side)] =
                        project(input[tensor_index(c, row, column, side, side)]);
                }
            }
        }
    }
    for (int mode = YOLOV8S_BASELINE; mode <= YOLOV8S_DIRECT; ++mode) {
        size_t scratch_count = yolov8s_sppf_scratch_floats(side, HIDDEN, (yolov8s_mode)mode);
        CHECK(scratch_count == (mode == YOLOV8S_DIRECT ? 4 : 8) * count);
        float *scratch = allocate(scratch_count);
        pool_trace trace = {expected, count, side, 0};
        CHECK(yolov8s_sppf_forward(layers, side, (yolov8s_mode)mode, input, count, output,
                                   count, scratch, scratch_count - 1, check_trace, &trace) == MEMORY_CAPACITY);
        CHECK(trace.stages_seen == 0);
        CHECK(yolov8s_sppf_forward(layers, side, (yolov8s_mode)mode, input, count, output,
                                   count, scratch, scratch_count, check_trace, &trace) == MEMORY_OK);
        CHECK(trace.stages_seen == 4);
        for (size_t i = 0; i < count; ++i) {
            float sum = 0.0f;
            for (size_t stage = 0; stage < 4; ++stage)
                sum += expected[stage * count + i] * ((float)(stage + 1) / 4.0f);
            if (projected_activation == CONV_IDENTITY)
                CHECK(output[i] == sum);
            else
                CHECK(fabsf(output[i] - project(sum)) <= 1e-6f);
        }
        _mm_free(scratch);
    }
    conv_layer_destroy(layers + 1);
    conv_layer_destroy(layers);
    _mm_free(output);
    _mm_free(expected);
    _mm_free(input);
}

int main(void)
{
    CHECK(yolov8s_c2f_scratch_floats(0, HIDDEN, 1, YOLOV8S_DIRECT) == 0);
    CHECK(yolov8s_c2f_scratch_floats(8, HIDDEN, 3, YOLOV8S_DIRECT) == 0);
    CHECK(yolov8s_sppf_scratch_floats(8, HIDDEN + 1, YOLOV8S_DIRECT) == 0);
    CHECK(yolov8s_sppf_scratch_floats(8, HIDDEN, (yolov8s_mode)2) == 0);
    CHECK(yolov8s_sppf_scratch_floats(INT_MAX, HIDDEN, YOLOV8S_DIRECT) == 0);
    for (int depth = 1; depth <= 2; ++depth)
        for (int shortcut = 0; shortcut <= 1; ++shortcut)
            check_c2f(depth, shortcut);
    check_sppf(20);
    check_sppf(32);
    check_sppf(64);
    puts("YOLOv8s C2f and SPPF block tests passed");
    return 0;
}
