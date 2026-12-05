#ifndef FASTCODE_YOLOV8S_BLOCKS_H
#define FASTCODE_YOLOV8S_BLOCKS_H

#include "conv_layer.h"
#include "yolov8s.h"

int yolov8s_sppf_pool(const float *input, float *output, int side, int channels);

size_t yolov8s_c2f_scratch_floats(int side, int hidden, int depth, yolov8s_mode mode);
size_t yolov8s_sppf_scratch_floats(int side, int hidden, yolov8s_mode mode);

/* C2f layers are cv1, then each bottleneck's cv1/cv2, then the final cv2. */
int yolov8s_c2f_forward(const conv_layer *layers, int depth, int shortcut, int side,
                        yolov8s_mode mode, const float *input, size_t input_count,
                        float *output, size_t output_count, float *scratch, size_t scratch_count);
int yolov8s_sppf_forward(const conv_layer *layers, int side, yolov8s_mode mode,
                         const float *input, size_t input_count, float *output, size_t output_count,
                         float *scratch, size_t scratch_count, yolov8s_trace trace, void *context);

#endif
