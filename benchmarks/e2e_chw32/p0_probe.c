#include <stddef.h>
#include "fused_probe_input.h"

/* Expose the original elementwise epilogue to the diagnostic harness. */
void chw32_p0_silu(const float *input, float *output, size_t count)
{
    const SiluConsts256 constants = init_silu_consts_256();
    for (size_t offset = 0; offset < count; offset += 32) {
        const __m512 lower = _mm512_load_ps(input + offset);
        const __m512 upper = _mm512_load_ps(input + offset + 16);
        avx256_silu_store32(lower, upper, constants, output + offset);
    }
}

/* Benchmark a layout-only RGB packing prototype at either block width. */
void chw32_p0_pack_rgb(const float *input, size_t spatial, int block, float *output)
{
    for (size_t p = 0; p < spatial; ++p) {
        for (int c = 0; c < block; ++c) {
            output[p * block + c] = c < 3 ? input[(size_t)c * spatial + p] : 0.0f;
        }
    }
}
