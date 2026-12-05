#ifndef FASTCODE_CONV_INTERNAL_H
#define FASTCODE_CONV_INTERNAL_H

#include "conv_layer.h"

int conv2d_check_spans(const float *source, size_t source_count, size_t needed_source,
                       const float *dest, size_t dest_count, size_t needed_dest,
                       size_t source_alignment);
int conv2d_pack_paired_oihw(conv2d_spec spec, const float *oihw, size_t oihw_count,
                            float *packed, size_t packed_count);

size_t conv_layer_packed_count(conv2d_spec spec);
int conv_layer_output_shape(conv2d_spec spec, int height, int width, conv2d_extent *out);
size_t conv_layer_param_count(conv2d_spec spec);
int conv_layer_prepare_affine(conv_layer *layer, conv2d_spec spec, conv_activation activation,
                               const float *weights, size_t weights_count,
                               const float *shift, const float *scale, size_t channels);

#endif
