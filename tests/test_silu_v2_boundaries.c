#include "silu.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

int main(void)
{
    enum { capacity = 137 };
    _Alignas(64) float input[capacity], output[capacity], inplace[capacity];
    const float cases[] = {-FLT_MAX, FLT_MAX, -100.0f, 100.0f, -INFINITY,
                           INFINITY, NAN, -0.0f, 0.0f, 1.25f, -1.25f};
    const float unwritten = 123456.0f;
    for (size_t count = 0; count <= capacity - 2; ++count) {
        for (size_t i = 0; i < capacity; ++i) {
            input[i] = cases[i % (sizeof(cases) / sizeof(*cases))];
            output[i] = unwritten;
        }
        memcpy(inplace, input, sizeof(input));
        /* The public ABI permits float-aligned pointers and both alias modes. */
        silu_f32(input + 1, output + 1, count);
        silu_f32(inplace + 1, inplace + 1, count);
        if (output[0] != unwritten || inplace[0] != input[0]) return 1;
        for (size_t i = count + 1; i < capacity; ++i) {
            if (output[i] != unwritten || memcmp(inplace + i, input + i, sizeof(float)))
                return 1;
        }
        for (size_t i = 1; i <= count; ++i) {
            const float x = input[i], y = output[i];
            if (x == -INFINITY || isnan(x)) {
                if (!isnan(y) || !isnan(inplace[i])) return 1;
            } else {
                if (y == unwritten || memcmp(output + i, inplace + i, sizeof(float))) return 1;
                if (x == INFINITY && y != INFINITY) return 1;
                if (isfinite(x) && !isfinite(y)) return 1;
                if (x < -99.0f && (fabsf(y) > 1e-6f || !signbit(y))) return 1;
                if (x > 99.0f && isfinite(x) && y != x) return 1;
                if (x == 0.0f && (y != 0.0f || !!signbit(y) != !!signbit(x))) return 1;
            }
        }
    }
    for (size_t i = 0; i < 64; ++i)
        input[i] = ((float)i - 31.0f) * 0.41f;
    silu_f32(input, output, 64);
    for (size_t count = 8; count < 64; count += 8) {
        silu_f32(input, inplace, count);
        if (memcmp(output, inplace, count * sizeof(float))) return 1;
    }
    puts("Unaligned in-place/disjoint SiLU passed 0..135 length, extrema, nonfinite and guard checks");
    return 0;
}
