#include "maxpool.h"
#include "memory_layout.h"

#include <stdio.h>
#include <stdlib.h>

static int check_pool(int side)
{
    const int channels = 256;
    const size_t count = (size_t)side * side * channels;
    float *input = malloc(count * sizeof(float));
    float *output = malloc(count * sizeof(float));
    float *reference = malloc(count * sizeof(float));
    if (!input || !output || !reference) exit(2);
    for (size_t i = 0; i < count; ++i)
        input[i] = -(float)(1 + ((i * 2654435761u) ^ (i >> 7)) % 1009);

    int failed = 0;
    for (int stage = 1; stage <= 3 && !failed; ++stage) {
        for (size_t i = 0; i < count; ++i) output[i] = NAN;
        for (int b = 0; b < channels / FASTCODE_ACTIVATION_BLOCK; ++b) {
            size_t block = (size_t)b * side * side * FASTCODE_ACTIVATION_BLOCK;
            for (int y = 0; y < side; ++y)
                for (int x = 0; x < side; ++x)
                    for (int c = 0; c < FASTCODE_ACTIVATION_BLOCK; ++c) {
                        float best = -INFINITY;
                        for (int ky = y - 2; ky <= y + 2; ++ky)
                            for (int kx = x - 2; kx <= x + 2; ++kx)
                                if (ky >= 0 && ky < side && kx >= 0 && kx < side) {
                                    float v = input[block + ((size_t)ky * side + kx) * FASTCODE_ACTIVATION_BLOCK + c];
                                    if (v > best) best = v;
                                }
                        reference[block + ((size_t)y * side + x) * FASTCODE_ACTIVATION_BLOCK + c] = best;
                    }
        }
        if (fast_maxpool2d(input, output, 1, side, side, channels, 5, 5, 1, 1, 2, 2))
            exit(2);
        for (size_t i = 0; i < count; ++i)
            if (output[i] != reference[i]) {
                fprintf(stderr, "maxpool side=%d stage=%d offset=%zu %.9g != %.9g\n",
                        side, stage, i, output[i], reference[i]);
                failed = 1;
                break;
            }
        float *swap = input;
        input = output;
        output = swap;
    }
    free(reference);
    free(output);
    free(input);
    return failed;
}

int main(void)
{
    if (check_pool(20) | check_pool(32) | check_pool(64)) return 1;
    puts("maxpool passed at sides 20, 32 and 64 for three consecutive stages");
    return 0;
}
