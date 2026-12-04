/* Compare a prepared dense input, an NHWC chunk followed by CHW16 packing,
 * and a zero-copy CHW16 block view. All output buffers are caller-owned. */
#define _POSIX_C_SOURCE 200809L
#include "chunk_nhwc.h"
#include "conv2D_newest.h"

#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double seconds(void)
{
    struct timespec value;
    if (!timespec_get(&value, TIME_UTC)) abort();
    return (double)value.tv_sec + value.tv_nsec * 1e-9;
}

static float *allocate(size_t count)
{
    float *p = _mm_malloc(count * sizeof(float), 64);
    if (!p) abort();
    return p;
}

static void pack_nhwc_half(const float *source, float *packed, int side, int channels,
                           int pitch)
{
    for (int c = 0; c < channels; c += 16)
        for (size_t pixel = 0; pixel < (size_t)side * side; ++pixel)
            memcpy(packed + (size_t)c * side * side + pixel * 16,
                    source + pixel * pitch + c, 16 * sizeof(float));
}

int main(void)
{
    const int images[] = {640, 1024, 2048};
    const char *names[] = {"dense_prepared", "nhwc_chunk_and_pack", "block_view"};
    puts("image,level,H,C,path,round,ms");
    for (size_t image = 0; image < sizeof(images) / sizeof(images[0]); ++image)
        for (int level = 2; level <= 5; ++level) {
            int side = images[image] >> level, channels = 32 << (level - 2);
            conv2d_spec spec = {channels, channels, 3, 1};
            size_t spatial = (size_t)side * side, count = spatial * channels;
            size_t weights_count = conv2d_packed_count(spec);
            float *parent = allocate(2 * count), *nhwc = allocate(2 * count);
            float *chunk = allocate(count), *dense = allocate(count);
            float *expected = allocate(count), *out = allocate(count);
            float *weights = allocate(weights_count), *packed = allocate(weights_count);
            for (size_t i = 0; i < 2 * count; ++i) nhwc[i] = ((int)(i % 113) - 56) * 0.001f;
            for (size_t i = 0; i < weights_count; ++i) weights[i] = ((int)(i % 103) - 51) * 0.003f;
            pack_nhwc_half(nhwc, parent, side, channels, 2 * channels);
            pack_nhwc_half(nhwc + channels, parent + count, side, channels, 2 * channels);
            memcpy(dense, parent + count, count * sizeof(float));
            if (conv2d_pack_oihw(spec, weights, weights_count, packed, weights_count) ||
                conv2d_forward(spec, side, side, dense, count, packed, weights_count, expected, count))
                abort();
            for (int round = -1; round < 7; ++round)
                for (int path = 0; path < 3; ++path) {
                    int mode = (round + 1 + path) % 3;
                    double start = seconds();
                    const float *src = mode == 2 ? parent + count : dense;
                    if (mode == 1) {
                        chunk2_nhwc_f32(NULL, chunk, nhwc, spatial, channels);
                        pack_nhwc_half(chunk, dense, side, channels, channels);
                    }
                    if (conv2d_forward(spec, side, side, src, count, packed, weights_count, out, count))
                        abort();
                    double elapsed = (seconds() - start) * 1000.0;
                    if (memcmp(expected, out, count * sizeof(float))) abort();
                    if (round >= 0)
                        printf("%d,%d,%d,%d,%s,%d,%.4f\n",
                               images[image], level, side, channels, names[mode], round, elapsed);
                }
            _mm_free(packed);
            _mm_free(weights);
            _mm_free(out);
            _mm_free(expected);
            _mm_free(dense);
            _mm_free(chunk);
            _mm_free(nhwc);
            _mm_free(parent);
        }
    return 0;
}
