#define _GNU_SOURCE
#include "yolov8s.h"
#include "chw32.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { MAX_CONVS = 64, MAX_TENSORS = 192, MAX_OPS = 160, MAX_INPUTS = 4 };

/* This order matches the kernel timing arrays in the public profile. */
enum kernel { CONV, ADD, CONCAT, MAXPOOL, UPSAMPLE, UPCONCAT };

enum layer_index {
    BACKBONE_P3 = 4,
    BACKBONE_P4 = 6,
    BACKBONE_P5 = 9,
    UPSAMPLE_P5 = 10,
    TOP_DOWN_P4 = 12,
    UPSAMPLE_P4 = 13,
    OUTPUT_P3 = 15,
    OUTPUT_P4 = 18,
    OUTPUT_P5 = 21,
};

typedef struct {
    int input_channels, output_channels, kernel_size, stride;
    float *packed, *scale, *shift;
} conv_weights;

struct y8_weights {
    int count;
    y8_weight_info info;
    conv_weights conv[MAX_CONVS];
};

typedef struct {
    int side, channels, owner;
    int first_write, last_use;
    /* Owners store an arena offset. Views store an offset within their owner. */
    size_t offset, elements;
} tensor;

typedef struct {
    enum kernel kind;
    int output, input_count, inputs[MAX_INPUTS];
    int weight_index, layer, last_in_layer;
} operation;

struct y8_context {
    const y8_weights *weights;
    tensor tensors[MAX_TENSORS];
    operation operations[MAX_OPS];
    int layer_outputs[Y8_LAYERS];
    int tensor_count, operation_count, weights_used;
    int build_failed, features_ready;
    unsigned flags;
    float *arena;
    y8_buffer_info info;
};

static float *allocate_aligned_floats(size_t elements) {
    void *memory = NULL;
    int result = posix_memalign(&memory, 64, elements * sizeof(float));
    if (result) errno = result;
    return memory;
}

static double monotonic_ms(void) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC_RAW, &now);
    return 1000.0 * now.tv_sec + now.tv_nsec * 1e-6;
}

/* Weight loading and one-time convolution preparation. */

static int read_exact(FILE *file, void *destination, size_t bytes) {
    return fread(destination, 1, bytes, file) == bytes;
}

void y8_unload(y8_weights *weights) {
    if (!weights) return;
    for (int index = 0; index < weights->count; ++index) {
        free(weights->conv[index].packed);
        free(weights->conv[index].scale);
        free(weights->conv[index].shift);
    }
    free(weights);
}

int y8_weight_stats(const y8_weights *weights, y8_weight_info *info) {
    if (!weights || !info) return -1;
    *info = weights->info;
    return 0;
}

y8_weights *y8_load(const char *path) {
    if (!path) {
        errno = EINVAL;
        return NULL;
    }
    double file_start = monotonic_ms();
    FILE *file = fopen(path, "rb");
    if (!file) return NULL;

    y8_weights *model = calloc(1, sizeof(*model));
    float *raw_weights = NULL;
    float *bn_parameters = NULL;
    unsigned char magic[8];
    uint32_t record_count;
    int error = EINVAL;
    if (!model) {
        error = ENOMEM;
        goto fail;
    }
    model->info.file_ms = monotonic_ms() - file_start;
    file_start = monotonic_ms();
    if (!read_exact(file, magic, sizeof(magic)) || memcmp(magic, "Y8SFP32\1", 8) ||
        !read_exact(file, &record_count, sizeof(record_count)) ||
        !record_count || record_count > MAX_CONVS) goto fail;
    model->info.file_ms += monotonic_ms() - file_start;
    model->count = (int)record_count;

    for (int index = 0; index < model->count; ++index) {
        uint32_t geometry[5];
        float epsilon;
        file_start = monotonic_ms();
        if (!read_exact(file, geometry, sizeof(geometry)) ||
            !read_exact(file, &epsilon, sizeof(epsilon))) goto fail;
        uint32_t input_channels = geometry[0];
        uint32_t output_channels = geometry[1];
        uint32_t kernel_size = geometry[2];
        uint32_t stride = geometry[3];
        uint32_t has_bias = geometry[4];
        if (!input_channels || input_channels > 1024 ||
            (input_channels != 3 && input_channels % 32) ||
            !output_channels || output_channels > 1024 || output_channels % 32 ||
            (kernel_size != 1 && kernel_size != 3) ||
            (stride != 1 && (kernel_size != 3 || stride != 2)) || has_bias > 1 ||
            !(epsilon > 0 && isfinite(epsilon))) goto fail;
        model->info.file_ms += monotonic_ms() - file_start;

        conv_weights *conv = &model->conv[index];
        conv->input_channels = input_channels;
        conv->output_channels = output_channels;
        conv->kernel_size = kernel_size;
        conv->stride = stride;
        size_t weights_per_input = (size_t)output_channels * kernel_size * kernel_size;
        size_t raw_elements = input_channels * weights_per_input;
        size_t packed_elements = chw32_channels(input_channels) * weights_per_input;
        size_t bn_elements = (size_t)output_channels * (4 + has_bias);
        raw_weights = malloc(raw_elements * sizeof(float));
        bn_parameters = malloc(bn_elements * sizeof(float));
        conv->packed = allocate_aligned_floats(packed_elements);
        conv->scale = allocate_aligned_floats(output_channels);
        conv->shift = allocate_aligned_floats(output_channels);
        if (!raw_weights || !bn_parameters || !conv->packed || !conv->scale || !conv->shift) {
            error = ENOMEM;
            goto fail;
        }

        file_start = monotonic_ms();
        if (!read_exact(file, raw_weights, raw_elements * sizeof(float)) ||
            !read_exact(file, bn_parameters, bn_elements * sizeof(float))) goto fail;
        model->info.file_ms += monotonic_ms() - file_start;
        const float *mean = bn_parameters;
        const float *variance = bn_parameters + output_channels;
        const float *gamma = bn_parameters + 2 * output_channels;
        const float *beta = bn_parameters + 3 * output_channels;
        const float *bias = has_bias ? bn_parameters + 4 * output_channels : NULL;
        for (size_t element = 0; element < raw_elements; ++element) {
            if (!isfinite(raw_weights[element])) goto fail;
        }
        for (size_t element = 0; element < bn_elements; ++element) {
            if (!isfinite(bn_parameters[element])) goto fail;
        }
        for (uint32_t channel = 0; channel < output_channels; ++channel) {
            if (!(variance[channel] + epsilon > 0)) goto fail;
        }

        /* Pack once and precompute BatchNorm coefficients for the fused epilogue. */
        double pack_start = monotonic_ms();
        chw32_pack_weights(raw_weights, input_channels, output_channels, kernel_size, conv->packed);
        chw32_prepare_bn(mean, variance, gamma, beta, bias, epsilon, output_channels,
                         conv->scale, conv->shift);
        model->info.pack_ms += monotonic_ms() - pack_start;
        model->info.packed_bytes += (packed_elements + 2 * (size_t)output_channels) * sizeof(float);
        for (uint32_t channel = 0; channel < output_channels; ++channel) {
            if (!isfinite(conv->scale[channel]) || !isfinite(conv->shift[channel])) goto fail;
        }
        free(raw_weights);
        raw_weights = NULL;
        free(bn_parameters);
        bn_parameters = NULL;
    }

    file_start = monotonic_ms();
    if (fgetc(file) != EOF || ferror(file)) goto fail;
    fclose(file);
    model->info.file_ms += monotonic_ms() - file_start;
    return model;

fail:
    free(raw_weights);
    free(bn_parameters);
    y8_unload(model);
    fclose(file);
    errno = error;
    return NULL;
}

/* Graph construction records kernel calls and activation lifetimes once per context. */

static int new_tensor(y8_context *ctx, int side, int channels) {
    if (ctx->tensor_count == MAX_TENSORS || side <= 0 || !chw32_channels(channels)) {
        ctx->build_failed = 1;
        return 0;
    }
    int id = ctx->tensor_count++;
    ctx->tensors[id] = (tensor){
        .side = side, .channels = channels, .owner = id,
        .first_write = INT_MAX, .last_use = -1,
        .elements = (size_t)side * side * chw32_channels(channels),
    };
    return id;
}

static int channel_view(y8_context *ctx, int id, int first_channel, int channels) {
    const tensor parent = ctx->tensors[id];
    if (ctx->tensor_count == MAX_TENSORS || first_channel < 0 || channels <= 0 ||
        first_channel % 32 || channels % 32 || first_channel + channels > parent.channels) {
        ctx->build_failed = 1;
        return 0;
    }
    /* Whole CHW32 channel blocks are contiguous, including views of views. */
    size_t plane = (size_t)parent.side * parent.side;
    int child = ctx->tensor_count++;
    ctx->tensors[child] = (tensor){
        .side = parent.side, .channels = channels, .owner = parent.owner,
        .offset = parent.offset + plane * first_channel, .elements = plane * channels,
    };
    return child;
}

static void append_operation(y8_context *ctx, enum kernel kind, int output,
                             const int inputs[], int input_count, int weight_index) {
    if (ctx->build_failed || ctx->operation_count == MAX_OPS) {
        ctx->build_failed = 1;
        return;
    }
    int step = ctx->operation_count++;
    tensor *owner = &ctx->tensors[ctx->tensors[output].owner];
    if (owner->first_write == INT_MAX) owner->first_write = step;
    owner->last_use = step;

    operation *op = &ctx->operations[step];
    *op = (operation){
        .kind = kind, .output = output, .input_count = input_count, .weight_index = weight_index,
    };
    for (int index = 0; index < input_count; ++index) {
        op->inputs[index] = inputs[index];
        ctx->tensors[ctx->tensors[inputs[index]].owner].last_use = step;
    }
}

static int conv_output_side(int input_side, int stride) {
    return (input_side - 1) / stride + 1;
}

static int conv_to(y8_context *ctx, int input, int output, int channels, int kernel_size,
                   int stride) {
    const tensor source = ctx->tensors[input];
    const tensor destination = ctx->tensors[output];
    if (ctx->weights_used >= ctx->weights->count || destination.channels != channels ||
        destination.side != conv_output_side(source.side, stride)) {
        ctx->build_failed = 1;
        return output;
    }
    const conv_weights *weights = &ctx->weights->conv[ctx->weights_used];
    if (weights->input_channels != source.channels || weights->output_channels != channels ||
        weights->kernel_size != kernel_size || weights->stride != stride) {
        ctx->build_failed = 1;
        return output;
    }

    /* The reported FLOP count includes only filter taps inside the image. */
    int valid_taps = 0;
    for (int row = 0; row < destination.side; ++row) {
        for (int tap = 0; tap < kernel_size; ++tap) {
            int input_row = row * stride + tap - kernel_size / 2;
            valid_taps += (unsigned)input_row < (unsigned)source.side;
        }
    }
    ctx->info.conv_flops += 2.0 * valid_taps * valid_taps * source.channels * destination.channels;
    append_operation(ctx, CONV, output, &input, 1, ctx->weights_used++);
    return output;
}

static int conv(y8_context *ctx, int input, int channels, int kernel_size, int stride) {
    int output_side = conv_output_side(ctx->tensors[input].side, stride);
    int output = new_tensor(ctx, output_side, channels);
    return conv_to(ctx, input, output, channels, kernel_size, stride);
}

static int concat(y8_context *ctx, const int inputs[], int input_count) {
    int channels = 0;
    for (int index = 0; index < input_count; ++index) {
        channels += ctx->tensors[inputs[index]].channels;
    }
    int output = new_tensor(ctx, ctx->tensors[inputs[0]].side, channels);
    append_operation(ctx, CONCAT, output, inputs, input_count, -1);
    return output;
}

static int c2f(y8_context *ctx, int input, int channels, int bottlenecks, int shortcut) {
    int hidden_channels = channels / 2;
    int part_count = 2 + bottlenecks;
    int parts[MAX_INPUTS];
    int joined = 0;
    int stem;

    /* Write the two stem halves and each bottleneck into their final concat spans. */
    if (ctx->flags & Y8_DIRECT_C2F) {
        joined = new_tensor(ctx, ctx->tensors[input].side, part_count * hidden_channels);
        stem = conv_to(ctx, input, channel_view(ctx, joined, 0, channels), channels, 1, 1);
        ctx->info.avoided_copy_bytes += 2 * ctx->tensors[joined].elements * sizeof(float);
    } else {
        stem = conv(ctx, input, channels, 1, 1);
    }
    parts[0] = channel_view(ctx, stem, 0, hidden_channels);
    parts[1] = channel_view(ctx, stem, hidden_channels, hidden_channels);

    for (int part = 2; part < part_count; ++part) {
        int bottleneck_input = parts[part - 1];
        int intermediate = conv(ctx, bottleneck_input, hidden_channels, 3, 1);
        int output;
        if (joined) {
            int span = channel_view(ctx, joined, part * hidden_channels, hidden_channels);
            output = conv_to(ctx, intermediate, span, hidden_channels, 3, 1);
        } else {
            output = conv(ctx, intermediate, hidden_channels, 3, 1);
        }
        /* Residual add can overwrite the second convolution's output in place. */
        if (shortcut) append_operation(ctx, ADD, output, (int[]){output, bottleneck_input}, 2, -1);
        parts[part] = output;
    }
    if (!joined) joined = concat(ctx, parts, part_count);
    return conv(ctx, joined, channels, 1, 1);
}

static int sppf(y8_context *ctx, int input) {
    enum { REDUCED_CHANNELS = 256, PART_COUNT = 4 };
    int side = ctx->tensors[input].side;
    int parts[PART_COUNT];
    int joined = 0;

    /* 1x1 reduction followed by three serial 5x5 pools. In direct mode all
     * four outputs share one concat allocation, with disjoint channel spans. */
    if (ctx->flags & Y8_DIRECT_SPPF) {
        joined = new_tensor(ctx, side, PART_COUNT * REDUCED_CHANNELS);
        int span = channel_view(ctx, joined, 0, REDUCED_CHANNELS);
        parts[0] = conv_to(ctx, input, span, REDUCED_CHANNELS, 1, 1);
        ctx->info.avoided_copy_bytes += 2 * ctx->tensors[joined].elements * sizeof(float);
    } else {
        parts[0] = conv(ctx, input, REDUCED_CHANNELS, 1, 1);
    }
    for (int part = 1; part < PART_COUNT; ++part) {
        parts[part] = joined ? channel_view(ctx, joined, part * REDUCED_CHANNELS, REDUCED_CHANNELS)
                             : new_tensor(ctx, side, REDUCED_CHANNELS);
        append_operation(ctx, MAXPOOL, parts[part], &parts[part - 1], 1, -1);
    }
    if (!joined) joined = concat(ctx, parts, PART_COUNT);
    return conv(ctx, joined, 512, 1, 1);
}

static int upsample(y8_context *ctx, int input) {
    const tensor source = ctx->tensors[input];
    int output = new_tensor(ctx, 2 * source.side, source.channels);
    append_operation(ctx, UPSAMPLE, output, &input, 1, -1);
    return output;
}

static int top_down_join(y8_context *ctx, int input, int skip, int *upsample_output) {
    const int inputs[] = {input, skip};
    if (!(ctx->flags & Y8_FUSED_TOP_JOIN)) return concat(ctx, inputs, 2);

    /* Upsample directly into the concat output. The first span is the logical
     * upsample layer output and is exposed as a view for tracing. */
    int channels = ctx->tensors[input].channels;
    int joined = new_tensor(ctx, ctx->tensors[skip].side, channels + ctx->tensors[skip].channels);
    *upsample_output = channel_view(ctx, joined, 0, channels);
    ctx->info.avoided_copy_bytes += 2 * ctx->tensors[*upsample_output].elements * sizeof(float);
    append_operation(ctx, UPCONCAT, joined, inputs, 2, -1);
    return joined;
}

static int bottom_up_downsample(y8_context *ctx, int input, int channels, int skip) {
    if (!(ctx->flags & Y8_DIRECT_BOTTOM_JOIN)) return conv(ctx, input, channels, 3, 2);

    /* Reserve the join output early so the stride-2 conv writes its first span. */
    int joined = new_tensor(ctx, ctx->tensors[skip].side, channels + ctx->tensors[skip].channels);
    int first_span = channel_view(ctx, joined, 0, channels);
    ctx->info.avoided_copy_bytes += 2 * ctx->tensors[first_span].elements * sizeof(float);
    return conv_to(ctx, input, first_span, channels, 3, 2);
}

static int bottom_up_join(y8_context *ctx, int downsampled, int skip) {
    if (!(ctx->flags & Y8_DIRECT_BOTTOM_JOIN)) return concat(ctx, (int[]){downsampled, skip}, 2);

    /* Only the saved skip needs copying. The downsampled span is already in place. */
    int joined = ctx->tensors[downsampled].owner;
    int skip_span = channel_view(ctx, joined, ctx->tensors[downsampled].channels,
                                 ctx->tensors[skip].channels);
    append_operation(ctx, CONCAT, skip_span, &skip, 1, -1);
    return joined;
}

static void build_graph(y8_context *ctx, int side) {
    /* Tensor 0 describes the caller-owned RGB input. */
    new_tensor(ctx, side, 3);
    int *outputs = ctx->layer_outputs;
    for (int layer = 0; layer < Y8_LAYERS; ++layer) {
        int input = layer ? outputs[layer - 1] : 0;
        int first_operation = ctx->operation_count;
        int output;
        switch (layer) {
        /* Backbone: downsample to strides 8, 16, and 32 and retain their features. */
        case 0:           output = conv(ctx, input, 32, 3, 2); break;
        case 1:           output = conv(ctx, input, 64, 3, 2); break;
        case 2:           output = c2f(ctx, input, 64, 1, 1); break;
        case 3:           output = conv(ctx, input, 128, 3, 2); break;
        case BACKBONE_P3: output = c2f(ctx, input, 128, 2, 1); break;
        case 5:           output = conv(ctx, input, 256, 3, 2); break;
        case BACKBONE_P4: output = c2f(ctx, input, 256, 2, 1); break;
        case 7:           output = conv(ctx, input, 512, 3, 2); break;
        case 8:           output = c2f(ctx, input, 512, 1, 1); break;
        case BACKBONE_P5: output = sppf(ctx, input); break;

        /* Top-down neck: upsample twice and join the matching backbone features. */
        case UPSAMPLE_P5:
        case UPSAMPLE_P4:
            if (ctx->flags & Y8_FUSED_TOP_JOIN) {
                /* Pass the low-resolution tensor to the fused join at the next layer. */
                outputs[layer] = input;
                continue;
            }
            output = upsample(ctx, input);
            break;
        case 11:
            output = top_down_join(ctx, input, outputs[BACKBONE_P4], &outputs[UPSAMPLE_P5]);
            break;
        case TOP_DOWN_P4: output = c2f(ctx, input, 256, 1, 0); break;
        case 14:
            output = top_down_join(ctx, input, outputs[BACKBONE_P3], &outputs[UPSAMPLE_P4]);
            break;
        case OUTPUT_P3: output = c2f(ctx, input, 128, 1, 0); break;

        /* Bottom-up neck: downsample P3 and P4 to build the next detection scales. */
        case 16:        output = bottom_up_downsample(ctx, input, 128, outputs[TOP_DOWN_P4]); break;
        case 17:        output = bottom_up_join(ctx, input, outputs[TOP_DOWN_P4]); break;
        case OUTPUT_P4: output = c2f(ctx, input, 256, 1, 0); break;
        case 19:        output = bottom_up_downsample(ctx, input, 256, outputs[BACKBONE_P5]); break;
        case 20:        output = bottom_up_join(ctx, input, outputs[BACKBONE_P5]); break;
        case OUTPUT_P5: output = c2f(ctx, input, 512, 1, 0); break;
        default: ctx->build_failed = 1; return;
        }
        if (ctx->build_failed) return;
        outputs[layer] = output;
        for (int step = first_operation; step < ctx->operation_count; ++step) {
            ctx->operations[step].layer = layer;
        }
        ctx->operations[ctx->operation_count - 1].last_in_layer = 1;
    }

    /* Keep all three detection features available after the final kernel. */
    const int feature_layers[] = {OUTPUT_P3, OUTPUT_P4, OUTPUT_P5};
    for (size_t index = 0; index < sizeof(feature_layers) / sizeof(feature_layers[0]); ++index) {
        int feature = outputs[feature_layers[index]];
        ctx->tensors[ctx->tensors[feature].owner].last_use = ctx->operation_count;
    }
}

static size_t find_arena_offset(const y8_context *ctx, int id, int step) {
    size_t elements = ctx->tensors[id].elements;
    size_t offset = 0;
    for (;;) {
        size_t next_offset = offset;
        for (int other_id = 1; other_id < ctx->tensor_count; ++other_id) {
            const tensor *other = &ctx->tensors[other_id];
            if (other->owner != other_id || other->last_use < step ||
                other->first_write > step || (other->first_write == step && other_id >= id)) {
                continue;
            }
            size_t other_end = other->offset + other->elements;
            if (offset < other_end && other->offset < offset + elements && other_end > next_offset) {
                next_offset = other_end;
            }
        }
        if (next_offset == offset) return offset;
        offset = next_offset;
    }
}

static size_t plan_arena(y8_context *ctx) {
    size_t arena_elements = 0;
    size_t peak_live_elements = 0;
    for (int step = 0; step <= ctx->operation_count; ++step) {
        size_t live_elements = 0;
        for (int id = 1; id < ctx->tensor_count; ++id) {
            tensor *activation = &ctx->tensors[id];
            if (activation->owner != id || activation->first_write > step ||
                activation->last_use < step) continue;
            live_elements += activation->elements;
            if (activation->first_write != step) continue;

            /* Reuse storage after its last use. Inputs and outputs of the same
             * operation are live together unless an explicit view aliases them. */
            activation->offset = find_arena_offset(ctx, id, step);
            size_t end = activation->offset + activation->elements;
            if (end > arena_elements) arena_elements = end;
        }
        if (live_elements > peak_live_elements) peak_live_elements = live_elements;
    }
    ctx->info.peak_live_bytes = peak_live_elements * sizeof(float);
    return arena_elements;
}

y8_context *y8_create(const y8_weights *weights, int side, unsigned flags) {
    if (!weights || side < 32 || side > 2048 || side % 32 || flags > 15) {
        errno = EINVAL;
        return NULL;
    }
    y8_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    ctx->weights = weights;
    ctx->flags = flags;
    build_graph(ctx, side);
    if (ctx->build_failed || ctx->weights_used != weights->count) {
        free(ctx);
        errno = EINVAL;
        return NULL;
    }

    size_t elements = plan_arena(ctx);
    ctx->arena = allocate_aligned_floats(elements);
    if (!ctx->arena) {
        free(ctx);
        return NULL;
    }
    memset(ctx->arena, 0, elements * sizeof(float));
    ctx->info.arena_bytes = elements * sizeof(float);
    ctx->info.input_bytes = ctx->tensors[0].elements * sizeof(float);
    return ctx;
}

void y8_destroy(y8_context *ctx) {
    if (!ctx) return;
    free(ctx->arena);
    free(ctx);
}

int y8_info(const y8_context *ctx, y8_buffer_info *info) {
    if (!ctx || !info) return -1;
    *info = ctx->info;
    return 0;
}

/* Inference replays the planned operations using the same arena on every call. */

static float *tensor_data(const y8_context *ctx, int id) {
    const tensor activation = ctx->tensors[id];
    size_t offset = activation.offset;
    if (activation.owner != id) offset += ctx->tensors[activation.owner].offset;
    return ctx->arena + offset;
}

static void execute_operation(const y8_context *ctx, const operation *op, const float *rgb,
                              int threads, int direct_rgb) {
    int input = op->inputs[0];
    const float *source = input ? tensor_data(ctx, input) : rgb;
    float *destination = tensor_data(ctx, op->output);
    const tensor shape = ctx->tensors[input];
    switch (op->kind) {
    case CONV: {
        const conv_weights *weights = &ctx->weights->conv[op->weight_index];
        if (direct_rgb && !input) {
            /* The stem reads HWC RGB directly and writes CHW32, avoiding a packed input. */
            chw32_stem_rgb(source, shape.side, shape.side, weights->packed, weights->scale,
                           weights->shift, destination, threads);
        } else {
            chw32_conv(source, shape.side, shape.side, shape.channels, weights->packed,
                       weights->output_channels, weights->kernel_size, weights->stride,
                       weights->scale, weights->shift, destination, threads);
        }
        break;
    }
    case ADD:
        chw32_add(source, tensor_data(ctx, op->inputs[1]), shape.side, shape.side,
                  shape.channels, destination, threads);
        break;
    case CONCAT: {
        chw32_view parts[MAX_INPUTS];
        for (int index = 0; index < op->input_count; ++index) {
            int part = op->inputs[index];
            parts[index] = (chw32_view){tensor_data(ctx, part), ctx->tensors[part].channels};
        }
        chw32_concat(parts, op->input_count, shape.side, shape.side, destination, threads);
        break;
    }
    case MAXPOOL:
        chw32_maxpool5(source, shape.side, shape.side, shape.channels, destination, threads);
        break;
    case UPSAMPLE:
        chw32_upsample2(source, shape.side, shape.side, shape.channels, destination, threads);
        break;
    case UPCONCAT: {
        int skip = op->inputs[1];
        chw32_upconcat2(source, shape.side, shape.side, shape.channels, tensor_data(ctx, skip),
                        ctx->tensors[skip].channels, destination, threads);
        break;
    }
    }
}

static int trace_layer(const y8_context *ctx, int layer, y8_trace trace, void *trace_data) {
    int output = ctx->layer_outputs[layer];
    const tensor shape = ctx->tensors[output];
    return trace(layer, tensor_data(ctx, output), shape.side, shape.channels, trace_data);
}

static int run_graph(y8_context *ctx, const float *rgb, int threads, y8_trace trace,
                     void *trace_data, y8_profile *profile, int direct_rgb) {
    if (!ctx) return -1;
    ctx->features_ready = 0;
    if (!rgb || (!direct_rgb && (uintptr_t)rgb % 64) || threads < 1 || threads > 8) return -1;
    if (profile) memset(profile, 0, sizeof(*profile));

    for (int step = 0; step < ctx->operation_count; ++step) {
        const operation *op = &ctx->operations[step];
        double start = profile ? monotonic_ms() : 0;
        execute_operation(ctx, op, rgb, threads, direct_rgb);
        if (profile) {
            double duration_ms = monotonic_ms() - start;
            profile->layer_ms[op->layer] += duration_ms;
            profile->kernel_ms[op->kind] += duration_ms;
            ++profile->calls[op->kind];
        }
        if (trace && op->last_in_layer) {
            /* The fused join produces two logical layers in one kernel call. */
            if (op->kind == UPCONCAT && trace_layer(ctx, op->layer - 1, trace, trace_data)) return -1;
            if (trace_layer(ctx, op->layer, trace, trace_data)) return -1;
        }
    }
    ctx->features_ready = 1;
    return 0;
}

int y8_run(y8_context *ctx, const float *rgb, int threads, y8_trace trace,
           void *trace_data, y8_profile *profile) {
    return run_graph(ctx, rgb, threads, trace, trace_data, profile, 0);
}

int y8_run_rgb(y8_context *ctx, const float *rgb, int threads, y8_trace trace,
               void *trace_data, y8_profile *profile) {
    return run_graph(ctx, rgb, threads, trace, trace_data, profile, 1);
}

const float *y8_feature(const y8_context *ctx, int layer) {
    if (!ctx || !ctx->features_ready ||
        (layer != OUTPUT_P3 && layer != OUTPUT_P4 && layer != OUTPUT_P5)) return NULL;
    return tensor_data(ctx, ctx->layer_outputs[layer]);
}

int y8_openmp_control(int threads, int repeats, int cpus[8], double *us) {
    if (threads < 1 || threads > 8 || repeats <= 0 || !cpus || !us) return -1;
    int count = 0;
    #pragma omp parallel num_threads(threads)
    {
        int worker = omp_get_thread_num();
        cpus[worker] = sched_getcpu();
        if (!worker) count = omp_get_num_threads();
    }
    double start = monotonic_ms();
    for (int trial = 0; trial < repeats; ++trial) {
        #pragma omp parallel num_threads(threads)
        {
            __asm__ volatile("" ::: "memory");
        }
    }
    *us = (monotonic_ms() - start) * 1000 / repeats;
    return count;
}
