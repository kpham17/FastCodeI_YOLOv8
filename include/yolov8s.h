#ifndef FASTCODE_YOLOV8S_H
#define FASTCODE_YOLOV8S_H

#include "memory_layout.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { YOLOV8S_BASELINE = 0, YOLOV8S_DIRECT = 1 } yolov8s_mode;
typedef struct yolov8s_model yolov8s_model;
typedef struct yolov8s_workspace yolov8s_workspace;

typedef struct {
    const float *data;
    size_t count;
    int channels;
    int side;
} yolov8s_feature;

typedef struct {
    size_t arena_bytes;
    size_t scratch_bytes;
    size_t input_bytes;
    size_t eliminated_copy_bytes;
} yolov8s_memory;

/* Trace views are read-only and valid only during the call. The index is
 * the graph layer, or the SPPF region (0..3) for isolated block tracing. */
typedef void (*yolov8s_trace)(void *context, int index, yolov8s_feature feature);

/* Number of contiguous channel lanes in a packed spatial value.
 * The model, workspace and returned views share this layout. */
int yolov8s_channel_block(void);

/* Load the validated P0 archive. Pass an output pointer initialized to NULL.
 * The model owns immutable prepared weights and may outlive many workspaces. */
int yolov8s_model_load(yolov8s_model **out, const char *manifest, const char *parameters);
size_t yolov8s_model_weight_bytes(const yolov8s_model *model);
void yolov8s_model_destroy(yolov8s_model *model);

/* Sides 640, 1024, and 2048. Eliminated bytes count copied payload once.
 * The workspace owns both the persistent packed RGB input and returned views. */
int yolov8s_workspace_size(int side, yolov8s_mode mode, yolov8s_memory *out);
int yolov8s_workspace_create(yolov8s_workspace **out, int side, yolov8s_mode mode);
void yolov8s_workspace_destroy(yolov8s_workspace *workspace);
int yolov8s_pack_input(yolov8s_workspace *workspace, const float *rgb, size_t count);

/* Batch one, prepacked input. Returns layers 15, 18 and 21 in that order.
 * Views remain valid until the next forward using this workspace or until
 * it is destroyed. Use separate workspaces for concurrent calls. */
int yolov8s_forward(const yolov8s_model *model, yolov8s_workspace *workspace,
                    yolov8s_feature output[3], yolov8s_trace trace, void *context);

/* Run a C2f or SPPF at its planned model resolution with disjoint, aligned,
 * caller-owned blocked input/output. SPPF can trace its four intermediate regions. */
int yolov8s_block_forward(const yolov8s_model *model, yolov8s_workspace *workspace, int layer,
                          const float *input, size_t input_count, float *output, size_t output_count,
                          yolov8s_trace trace, void *context);

#ifdef __cplusplus
}
#endif
#endif
