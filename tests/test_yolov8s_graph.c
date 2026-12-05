#include "yolov8s.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(P1_COUNT_ALLOCATIONS) && defined(__linux__)
static unsigned allocator_calls;
void *__real_malloc(size_t size);
void *__real_calloc(size_t count, size_t size);
void *__real_realloc(void *p, size_t size);
void __real_free(void *p);
int __real_posix_memalign(void **p, size_t alignment, size_t size);
void *__real_aligned_alloc(size_t alignment, size_t size);

void *__wrap_malloc(size_t size)
{
    ++allocator_calls;
    return __real_malloc(size);
}

void *__wrap_calloc(size_t count, size_t size)
{
    ++allocator_calls;
    return __real_calloc(count, size);
}

void *__wrap_realloc(void *p, size_t size)
{
    ++allocator_calls;
    return __real_realloc(p, size);
}

void __wrap_free(void *p)
{
    ++allocator_calls;
    __real_free(p);
}

int __wrap_posix_memalign(void **p, size_t alignment, size_t size)
{
    ++allocator_calls;
    return __real_posix_memalign(p, alignment, size);
}

void *__wrap_aligned_alloc(size_t alignment, size_t size)
{
    ++allocator_calls;
    return __real_aligned_alloc(alignment, size);
}
#endif

static void require(int condition, const char *message)
{
    if (!condition) {
        fprintf(stderr, "%s\n", message);
        exit(1);
    }
}

typedef struct {
    int side;
    int next;
    yolov8s_feature retained[3];
    float sentinels[3][3];
} graph_trace;

static void trace_layer(void *opaque, int layer, yolov8s_feature feature)
{
    static const int channels[] = {
        32,64,64,128,128,256,256,512,512,512,512,768,256,256,384,128,128,384,256,256,768,512
    };
    static const int divisor[] = {
        2,4,4,8,8,16,16,32,32,32,16,16,16,8,8,8,16,16,16,32,32,32
    };
    graph_trace *trace = opaque;
    require(layer == trace->next++ && layer < 22, "Unexpected trace order");
    require(feature.channels == channels[layer] && feature.side == trace->side / divisor[layer],
            "Unexpected trace shape");
    require(feature.data != NULL && feature.count == (size_t)feature.channels * feature.side * feature.side,
            "Invalid trace capacity");
    if (layer == 15 || layer == 18 || layer == 21) {
        int slot = (layer - 15) / 3;
        trace->retained[slot] = feature;
        trace->sentinels[slot][0] = feature.data[0];
        trace->sentinels[slot][1] = feature.data[feature.count / 2];
        trace->sentinels[slot][2] = feature.data[feature.count - 1];
    }
}

int main(int argc, char **argv)
{
    require(yolov8s_channel_block() == FASTCODE_ACTIVATION_BLOCK, "Unexpected activation layout");
    if (argc != 3) {
        fprintf(stderr, "usage: %s params.tsv params.f32\n", argv[0]);
        return 2;
    }
    for (int i = 0; i < 3; ++i) {
        int side = (int[]){640, 1024, 2048}[i];
        yolov8s_memory direct, baseline;
        require(!yolov8s_workspace_size(side, YOLOV8S_DIRECT, &direct) &&
                !yolov8s_workspace_size(side, YOLOV8S_BASELINE, &baseline), "Workspace plan failed");
        require(direct.input_bytes == (size_t)FASTCODE_ACTIVATION_BLOCK * side * side * sizeof(float) &&
                direct.scratch_bytes < baseline.scratch_bytes && direct.eliminated_copy_bytes &&
                !baseline.eliminated_copy_bytes, "Unexpected workspace sizes");
    }
    yolov8s_memory invalid;
    require(yolov8s_workspace_size(641, YOLOV8S_DIRECT, &invalid) == MEMORY_BAD_ARGUMENT,
            "Unsupported input side accepted");

    yolov8s_model *model = NULL;
    yolov8s_workspace *direct = NULL, *baseline = NULL;
    enum { side = 640, count = 3 * side * side };
    float *rgb = malloc(count * sizeof(float));
    require(rgb != NULL, "RGB allocation failed");
    require(!yolov8s_model_load(&model, argv[1], argv[2]) && yolov8s_model_weight_bytes(model) > 0,
            "Model load failed");
    require(!yolov8s_workspace_create(&direct, side, YOLOV8S_DIRECT) &&
            !yolov8s_workspace_create(&baseline, side, YOLOV8S_BASELINE), "Workspace allocation failed");

    yolov8s_feature out[3], reference[3];
    require(yolov8s_forward(model, direct, out, NULL, NULL) == MEMORY_BAD_ARGUMENT,
            "Forward accepted an unpacked workspace");
    require(yolov8s_pack_input(direct, rgb, count - 1) == MEMORY_CAPACITY,
            "Short RGB buffer accepted");
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < count; ++i)
            rgb[i] = (float)(((unsigned)i * 2654435761u + (unsigned)pass * 12837u) >> 24) / 255.0f;
        graph_trace trace = {.side = side};
#if defined(P1_COUNT_ALLOCATIONS) && defined(__linux__)
        unsigned calls_before = allocator_calls;
#endif
        require(!yolov8s_pack_input(direct, rgb, count) && !yolov8s_pack_input(baseline, rgb, count),
                "Input packing failed");
        require(!yolov8s_forward(model, direct, out, trace_layer, &trace) &&
                !yolov8s_forward(model, baseline, reference, NULL, NULL), "Graph forward failed");
#if defined(P1_COUNT_ALLOCATIONS) && defined(__linux__)
        require(allocator_calls == calls_before, "Allocator called during packing or forward");
#endif
        require(trace.next == 22, "Trace missed a boundary");
        for (int i = 0; i < 3; ++i) {
            require(out[i].data == trace.retained[i].data &&
                    out[i].count == reference[i].count, "Output view was lost");
            require(out[i].data[0] == trace.sentinels[i][0] &&
                    out[i].data[out[i].count / 2] == trace.sentinels[i][1] &&
                    out[i].data[out[i].count - 1] == trace.sentinels[i][2], "Retained output was overwritten");
            for (size_t j = 0; j < out[i].count; ++j)
                require(isfinite(out[i].data[j]), "Nonfinite feature");
            require(!memcmp(out[i].data, reference[i].data, out[i].count * sizeof(float)),
                    "Baseline and direct graph outputs differ");
        }
    }
    free(rgb);
    yolov8s_workspace_destroy(baseline);
    yolov8s_workspace_destroy(direct);
    yolov8s_model_destroy(model);
    model = NULL;
    direct = NULL;
    require(!yolov8s_model_load(&model, argv[1], argv[2]) &&
            !yolov8s_workspace_create(&direct, side, YOLOV8S_DIRECT),
            "Model or workspace recreation failed");
    yolov8s_workspace_destroy(direct);
    yolov8s_model_destroy(model);
    puts("640 graph passed repeat setup, forward, lifetime, shape, and bitwise equivalence checks");
    return 0;
}
