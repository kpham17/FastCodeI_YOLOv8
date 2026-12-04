#ifndef FASTCODE_CONV_LAYER_H
#define FASTCODE_CONV_LAYER_H

#include "conv2D_newest.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { CONV_IDENTITY = 0, CONV_SILU = 1 } conv_activation;

enum { CONV_ALLOCATION_FAILED = -6, CONV_BAD_PARAMETER_FILE = -7 };

typedef struct {
    const float *mean, *variance, *gamma, *beta;
    float epsilon;
    size_t count;
} conv_batchnorm;

typedef struct {
    conv2d_spec spec;
    conv_activation activation;
    float *params;
} conv_layer;

/* Start with a zero-initialized layer. On success it owns its packed
 * parameters and may be reused across callers. Do not copy an owning layer.
 * Parameters are copied from OIHW weights and optional bias. Pass NULL
 * for bn when there is no BN or when the checkpoint is already folded.
 * Counts are in floats. Failure leaves layer unchanged. */
int conv_layer_prepare(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                       const float *weights, size_t weights_count,
                       const float *bias, size_t bias_count, const conv_batchnorm *bn);

/* Use conv2d_output_shape(layer->spec, ...) to size caller-owned CHW16
 * buffers. Both must be aligned to 64 bytes and disjoint. */
int conv_layer_forward(const conv_layer *layer, int height, int width,
                       const float *input, size_t input_count, float *output, size_t output_count);
void conv_layer_destroy(conv_layer *layer);

/* Load a named layer from a complete YOLOv8s P0 manifest and FP32 file.
 * The manifest supplies folded OIHW weights and bias. Same ownership and
 * failure semantics as conv_layer_prepare. */
int conv_layer_load(conv_layer *layer, const char *manifest_path,
                    const char *parameters_path, const char *name);

#ifdef __cplusplus
}
#endif
#endif
