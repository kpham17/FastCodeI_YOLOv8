#ifndef MEMORY_LAYOUT_H
#define MEMORY_LAYOUT_H
#include <stddef.h>
/* Both builds use dense channel blocks. RGB alone is padded. */
#ifndef FASTCODE_ACTIVATION_BLOCK
#define FASTCODE_ACTIVATION_BLOCK 16
#endif
#if FASTCODE_ACTIVATION_BLOCK != 16 && FASTCODE_ACTIVATION_BLOCK != 32
#error Unsupported FP32 activation block width
#endif
#ifdef __cplusplus
extern "C" {
#endif
/* Dense FP32 [N][C/B][H][W][B] for B=FASTCODE_ACTIVATION_BLOCK.
 * Memory operators consume whole channel blocks. Counts are float elements.
 * A channel slice starts at c0*H*W for a block-aligned c0. */
typedef enum {
    MEMORY_OK=0, MEMORY_BAD_ARGUMENT=-1, MEMORY_CAPACITY=-2, MEMORY_OVERLAP=-3,
    MEMORY_UNSUPPORTED_ISA=-4, MEMORY_OVERFLOW=-5
} memory_status;
/* Select ZMM for L1-sized work, AVX2 for larger streams on ece020.
 * Define MEMORY_PORTABLE at build time to use the portable implementation. */
static inline size_t tensor_index(size_t c, size_t y, size_t x,
                                  size_t h, size_t w) {
    const size_t block = FASTCODE_ACTIVATION_BLOCK;
    return (((c/block)*h+y)*w+x)*block+c%block;
}
#ifdef __cplusplus
}
#endif
#endif
