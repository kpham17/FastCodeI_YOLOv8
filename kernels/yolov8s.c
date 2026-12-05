#include "yolov8s.h"
#include "yolov8s_blocks.h"
#include "conv_internal.h"
#include "fused_upconcat.h"
#include "universal_concat.h"

#include <immintrin.h>
#include <stddef.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

enum layer_kind { CONV, C2F, SPPF, UPSAMPLE, CONCAT };

typedef struct {
    enum layer_kind kind;
    int channels, divisor;
    int skip;
    int hidden, depth;
    bool shortcut;
} layer_spec;

/* The checkpoint's .f routes use the previous layer except for the second
 * concat input. Convolution parameter order comes from the P0 manifest. */
static const layer_spec graph[] = {
    {CONV,      32,  2, -1,   0, 0, false},
    {CONV,      64,  4, -1,   0, 0, false},
    {C2F,       64,  4, -1,  32, 1, true },
    {CONV,     128,  8, -1,   0, 0, false},
    {C2F,      128,  8, -1,  64, 2, true },
    {CONV,     256, 16, -1,   0, 0, false},
    {C2F,      256, 16, -1, 128, 2, true },
    {CONV,     512, 32, -1,   0, 0, false},
    {C2F,      512, 32, -1, 256, 1, true },
    {SPPF,     512, 32, -1, 256, 0, false},
    {UPSAMPLE, 512, 16, -1,   0, 0, false},
    {CONCAT,   768, 16,  6,   0, 0, false},
    {C2F,      256, 16, -1, 128, 1, false},
    {UPSAMPLE, 256,  8, -1,   0, 0, false},
    {CONCAT,   384,  8,  4,   0, 0, false},
    {C2F,      128,  8, -1,  64, 1, false},
    {CONV,     128, 16, -1,   0, 0, false},
    {CONCAT,   384, 16, 12,   0, 0, false},
    {C2F,      256, 16, -1, 128, 1, false},
    {CONV,     256, 32, -1,   0, 0, false},
    {CONCAT,   768, 32,  9,   0, 0, false},
    {C2F,      512, 32, -1, 256, 1, false}
};

static const char *const conv_names[] = {
#define P0_CONV(name, ci, co, k, stride, divisor) #name,
#include "yolov8s_p0_layers.def"
#undef P0_CONV
};

static const int outputs[] = {15, 18, 21};

enum {
    LAYER_COUNT = sizeof(graph) / sizeof(*graph),
    CONV_COUNT = sizeof(conv_names) / sizeof(*conv_names)
};

struct yolov8s_model {
    conv_layer conv[CONV_COUNT];
    size_t bytes;
};

typedef struct {
    size_t offset, count;
    int last_consumer;
} activation_slot;

typedef struct {
    activation_slot slot[LAYER_COUNT];
    size_t arena, scratch, input, copy_payload;
} workspace_plan;

struct yolov8s_workspace {
    int side;
    yolov8s_mode mode;
    bool packed;
    workspace_plan plan;
    float *storage;
};

static size_t elements(int side, int channels)
{
    return (size_t)side * side * channels;
}

static bool is_fused_concat(int i, yolov8s_mode mode)
{
    return mode == YOLOV8S_DIRECT && (i == 11 || i == 14);
}

static size_t first_fit(const workspace_plan *plan, int i, int first, size_t count)
{
    size_t position = 0;
    for (int j = 0; j < i; ) {
        activation_slot previous = plan->slot[j];
        if (previous.count && previous.last_consumer >= first &&
            position < previous.offset + previous.count && previous.offset < position + count) {
            position = previous.offset + previous.count;
            j = 0;
        } else {
            ++j;
        }
    }
    return position;
}

static int make_plan(int side, yolov8s_mode mode, workspace_plan *plan)
{
    if ((side != 640 && side != 1024 && side != 2048) ||
        (mode != YOLOV8S_BASELINE && mode != YOLOV8S_DIRECT))
        return MEMORY_BAD_ARGUMENT;

    *plan = (workspace_plan){.input = elements(side, FASTCODE_ACTIVATION_BLOCK)};
    for (int i = 0; i < LAYER_COUNT; ++i)
        plan->slot[i].last_consumer = i + 1;
    for (int i = 0; i < LAYER_COUNT; ++i)
        if (graph[i].skip >= 0)
            plan->slot[graph[i].skip].last_consumer = i;
    for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); ++i)
        plan->slot[outputs[i]].last_consumer = LAYER_COUNT;

    for (int i = 0; i < LAYER_COUNT; ++i) {
        layer_spec layer = graph[i];
        int feature_side = side / layer.divisor;
        size_t count = elements(feature_side, layer.channels);
        if (layer.kind == UPSAMPLE && mode == YOLOV8S_DIRECT) {
            plan->copy_payload += count;
            continue;
        }
        /* Fused output is produced at the earlier upsample step. Both
         * original inputs must be live when that output is written. */
        int first = is_fused_concat(i, mode) ? i - 1 : i;
        size_t offset = first_fit(plan, i, first, count);
        plan->slot[i].offset = offset;
        plan->slot[i].count = count;
        if (offset + count > plan->arena) plan->arena = offset + count;

        size_t scratch = 0;
        if (layer.kind == C2F) {
            scratch = yolov8s_c2f_scratch_floats(feature_side, layer.hidden, layer.depth, mode);
            if (mode == YOLOV8S_DIRECT)
                plan->copy_payload += (size_t)(4 + layer.depth) * elements(feature_side, layer.hidden);
        } else if (layer.kind == SPPF) {
            scratch = yolov8s_sppf_scratch_floats(feature_side, layer.hidden, mode);
            if (mode == YOLOV8S_DIRECT)
                plan->copy_payload += 4 * elements(feature_side, layer.hidden);
        }
        if (scratch > plan->scratch) plan->scratch = scratch;
    }
    return MEMORY_OK;
}

static size_t layer_conv_count(layer_spec layer)
{
    switch (layer.kind) {
    case CONV: return 1;
    case C2F: return (size_t)2 + 2 * layer.depth;
    case SPPF: return 2;
    default: return 0;
    }
}

int yolov8s_channel_block(void)
{
    return conv_layer_channel_block();
}

int yolov8s_model_load(yolov8s_model **out, const char *manifest, const char *parameters)
{
    if (!out || *out || !manifest || !parameters) return MEMORY_BAD_ARGUMENT;
    size_t expected = 0;
    for (int i = 0; i < LAYER_COUNT; ++i) expected += layer_conv_count(graph[i]);
    if (expected != CONV_COUNT) return MEMORY_BAD_ARGUMENT;

    yolov8s_model *model = calloc(1, sizeof(*model));
    if (!model) return CONV_ALLOCATION_FAILED;
    for (size_t i = 0; i < CONV_COUNT; ++i) {
        int status = conv_layer_load(&model->conv[i], manifest, parameters, conv_names[i]);
        if (status) {
            yolov8s_model_destroy(model);
            return status;
        }
        conv2d_spec spec = model->conv[i].spec;
        model->bytes += conv_layer_param_count(spec) * sizeof(float);
    }
    *out = model;
    return MEMORY_OK;
}

size_t yolov8s_model_weight_bytes(const yolov8s_model *model)
{
    return model ? model->bytes : 0;
}

void yolov8s_model_destroy(yolov8s_model *model)
{
    if (!model) return;
    for (size_t i = 0; i < CONV_COUNT; ++i) conv_layer_destroy(&model->conv[i]);
    free(model);
}

int yolov8s_workspace_size(int side, yolov8s_mode mode, yolov8s_memory *out)
{
    if (!out) return MEMORY_BAD_ARGUMENT;
    workspace_plan plan;
    int status = make_plan(side, mode, &plan);
    if (!status)
        *out = (yolov8s_memory){plan.arena * sizeof(float), plan.scratch * sizeof(float),
                                plan.input * sizeof(float), plan.copy_payload * sizeof(float)};
    return status;
}

int yolov8s_workspace_create(yolov8s_workspace **out, int side, yolov8s_mode mode)
{
    if (!out || *out) return MEMORY_BAD_ARGUMENT;
    workspace_plan plan;
    int status = make_plan(side, mode, &plan);
    if (status) return status;
    yolov8s_workspace *workspace = malloc(sizeof(*workspace));
    if (!workspace) return CONV_ALLOCATION_FAILED;
    float *storage = _mm_malloc((plan.input + plan.arena + plan.scratch) * sizeof(float), 64);
    if (!storage) {
        free(workspace);
        return CONV_ALLOCATION_FAILED;
    }
    *workspace = (yolov8s_workspace){.side = side, .mode = mode, .plan = plan, .storage = storage};
    *out = workspace;
    return MEMORY_OK;
}

void yolov8s_workspace_destroy(yolov8s_workspace *workspace)
{
    if (!workspace) return;
    _mm_free(workspace->storage);
    free(workspace);
}

int yolov8s_pack_input(yolov8s_workspace *workspace, const float *rgb, size_t count)
{
    if (!workspace) return MEMORY_BAD_ARGUMENT;
    int (*pack)(int, int, int, const float *, size_t, float *, size_t) =
        FASTCODE_ACTIVATION_BLOCK == 32 ? conv2d_pack_chw32 : conv2d_pack_chw16;
    int status = pack(3, workspace->side, workspace->side, rgb, count,
                                  workspace->storage, workspace->plan.input);
    if (!status) workspace->packed = true;
    return status;
}

static float *layer_buffer(const yolov8s_workspace *workspace, int i)
{
    return workspace->storage + workspace->plan.input + workspace->plan.slot[i].offset;
}

static yolov8s_feature feature_at(const yolov8s_workspace *workspace, int i)
{
    if (i < 0)
        return (yolov8s_feature){workspace->storage, workspace->plan.input, 3, workspace->side};
    return (yolov8s_feature){layer_buffer(workspace, i), workspace->plan.slot[i].count,
                              graph[i].channels, workspace->side / graph[i].divisor};
}

static int run_block(const conv_layer *conv, const yolov8s_workspace *workspace, int i,
                     const float *input, size_t input_count, float *output, size_t output_count,
                     yolov8s_trace trace, void *context)
{
    layer_spec layer = graph[i];
    int side = workspace->side / layer.divisor;
    float *scratch = workspace->storage + workspace->plan.input + workspace->plan.arena;
    size_t scratch_count = workspace->plan.scratch;
    if (layer.kind == C2F)
        return yolov8s_c2f_forward(conv, layer.depth, layer.shortcut, side, workspace->mode,
                                   input, input_count, output, output_count, scratch, scratch_count);
    return yolov8s_sppf_forward(conv, side, workspace->mode, input, input_count, output, output_count,
                                scratch, scratch_count, trace, context);
}

int yolov8s_block_forward(const yolov8s_model *model, yolov8s_workspace *workspace, int layer,
                          const float *input, size_t input_count, float *output, size_t output_count,
                          yolov8s_trace trace, void *context)
{
    if (!model || !workspace || layer < 0 || layer >= LAYER_COUNT ||
        (graph[layer].kind != C2F && graph[layer].kind != SPPF))
        return MEMORY_BAD_ARGUMENT;
    size_t offset = 0;
    for (int i = 0; i < layer; ++i) offset += layer_conv_count(graph[i]);
    return run_block(model->conv + offset, workspace, layer, input, input_count,
                     output, output_count, trace, context);
}

static void upsample_nearest(yolov8s_feature input, float *output)
{
    const int side = input.side;
    const int lanes = FASTCODE_ACTIVATION_BLOCK;
    const size_t row = (size_t)side * 2 * lanes;
    for (int block = 0; block < input.channels / lanes; ++block) {
        const float *src = input.data + (size_t)block * side * side * lanes;
        float *dst = output + (size_t)block * row * side * 2;
        for (int y = 0; y < side; ++y) {
            float *first = dst + (size_t)y * row * 2;
            for (int x = 0; x < side; ++x) {
                const float *pixel = src + ((size_t)y * side + x) * lanes;
                memcpy(first + x * (2 * lanes), pixel, lanes * sizeof(float));
                memcpy(first + x * (2 * lanes) + lanes, pixel, lanes * sizeof(float));
            }
            memcpy(first + row, first, row * sizeof(float));
        }
    }
}

int yolov8s_forward(const yolov8s_model *model, yolov8s_workspace *workspace,
                    yolov8s_feature output[3], yolov8s_trace trace, void *context)
{
    if (!model || !workspace || !workspace->packed || !output) return MEMORY_BAD_ARGUMENT;
    size_t conv = 0;
    for (int i = 0; i < LAYER_COUNT; ++i) {
        yolov8s_feature input = feature_at(workspace, i - 1);
        if (is_fused_concat(i + 1, workspace->mode)) {
            yolov8s_feature skip = feature_at(workspace, graph[i + 1].skip);
            yolov8s_feature result = feature_at(workspace, i + 1);
            int status = fused_upconcat_f32(input.data, input.count, skip.data, skip.count,
                                           layer_buffer(workspace, i + 1), result.count,
                                           input.side, input.side, input.channels, skip.channels);
            if (status) return status;
            if (trace) {
                yolov8s_feature upsampled = {result.data, elements(result.side, input.channels),
                                              input.channels, result.side};
                trace(context, i, upsampled);
                trace(context, i + 1, result);
            }
            ++i;
            continue;
        }

        layer_spec layer = graph[i];
        yolov8s_feature result = feature_at(workspace, i);
        float *dst = layer_buffer(workspace, i);
        int status = MEMORY_OK;
        switch (layer.kind) {
        case CONV:
            status = conv_layer_forward(&model->conv[conv], input.side, input.side,
                                        input.data, input.count, dst, result.count);
            break;
        case C2F:
        case SPPF:
            status = run_block(model->conv + conv, workspace, i, input.data, input.count,
                               dst, result.count, NULL, NULL);
            break;
        case UPSAMPLE:
            upsample_nearest(input, dst);
            break;
        case CONCAT: {
            yolov8s_feature skip = feature_at(workspace, layer.skip);
            universal_concat_view inputs[] = {
                {input.data, input.channels, input.count},
                {skip.data, skip.channels, skip.count}
            };
            status = universal_concat_f32(inputs, 2, dst, result.count, 1, result.side, result.side);
            break;
        }
        }
        if (status) return status;
        conv += layer_conv_count(layer);
        if (trace) trace(context, i, result);
    }
    for (size_t i = 0; i < sizeof(outputs) / sizeof(*outputs); ++i)
        output[i] = feature_at(workspace, outputs[i]);
    return MEMORY_OK;
}
