#ifndef FASTCODE_SILU_H
#define FASTCODE_SILU_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Caller owns count floats in each buffer. Exact in-place operation or
 * disjoint buffers only. NaNs propagate, +infinity stays +infinity,
 * and -infinity yields NaN as in torch.nn.functional.silu. */
void silu_f32(const float *input, float *output, size_t count);

#ifdef __cplusplus
}
#endif
#endif
