#include "batchnorm.h"
#include "fused_upconcat.h"
#include "residual_add.h"
#include "universal_concat.h"

#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *allocate(size_t count)
{
    float *buffer = _mm_malloc(count * sizeof(float), 64);
    if (!buffer) exit(2);
    return buffer;
}

static float sample(size_t index, unsigned seed)
{
    unsigned value = ((unsigned)index + seed) * 2654435761u;
    return ((int)((value ^ (value >> 11)) % 513u) - 256) / 256.0f;
}

static void require(int condition, const char *message, size_t index)
{
    if (!condition) {
        fprintf(stderr, "%s at index %zu\n", message, index);
        exit(1);
    }
}

static void fill(float *p, size_t count, unsigned seed)
{
    for (size_t i = 0; i < count; ++i) p[i] = sample(i, seed);
}

static void guards(float *base, size_t count)
{
    for (size_t i = 0; i < count + 32; ++i) base[i] = NAN;
}

static void check_guards(const float *base, size_t count)
{
    for (size_t i = 0; i < 16; ++i)
        require(isnan(base[i]) && isnan(base[16 + count + i]), "destination guard", i);
}

static void upconcat(int side, int cu, int cs)
{
    int doubled = side * 2;
    size_t nu = (size_t)cu * side * side;
    size_t ns = (size_t)cs * doubled * doubled;
    size_t total = 4 * nu + ns;
    float *up = allocate(nu), *skip = allocate(ns), *out = allocate(total + 32);
    fill(up, nu, 3);
    fill(skip, ns, 27);
    guards(out, total);
    require(!fused_upconcat_f32(up, nu, skip, ns, out + 16, total,
                                side, side, cu, cs), "fused upconcat status", 0);
    for (int y = 0; y < doubled; ++y)
        for (int x = 0; x < doubled; ++x)
            for (int c = 0; c < cu; ++c) {
                size_t target = tensor_index(c, y, x, doubled, doubled);
                size_t original = tensor_index(c, y / 2, x / 2, side, side);
                require(out[16 + target] == sample(original, 3), "nearest-neighbor upsample", target);
            }
    for (size_t i = 0; i < ns; ++i)
        require(out[16 + 4 * nu + i] == sample(i, 27) && skip[i] == sample(i, 27),
                "skip slice or source", i);
    for (size_t i = 0; i < nu; ++i) require(up[i] == sample(i, 3), "upsample source", i);
    check_guards(out, total);
    _mm_free(out);
    _mm_free(skip);
    _mm_free(up);
}

static void views(int side, int channels)
{
    size_t count = (size_t)channels * side * side;
    float *parent = allocate(2 * count);
    float *dst = allocate(3 * count + 32);
    float *sum = allocate(count + 32);
    fill(parent, count, 11);
    fill(parent + count, count, 29);
    guards(sum, count);
    require(!residual_add(sum + 16, count, parent + count, count, parent, count,
                          side, side, channels), "residual status", 0);
    for (size_t i = 0; i < count; ++i)
        require(sum[i + 16] == sample(i, 11) + sample(i, 29), "residual value", i);
    check_guards(sum, count);
    guards(dst, 3 * count);
    const universal_concat_view slices[] = {
        {parent, channels, count}, {parent + count, channels, count}, {sum + 16, channels, count}
    };
    require(!universal_concat_f32(slices, 3, dst + 16, 3 * count, 1, side, side),
            "concat status", 0);
    require(!memcmp(dst + 16, parent, 2 * count * sizeof(float)) &&
            !memcmp(dst + 16 + 2 * count, sum + 16, count * sizeof(float)), "concat order", 0);
    check_guards(dst, 3 * count);

    float *scale = allocate(channels), *offset = allocate(channels);
    float *mean = allocate(channels), *var = allocate(channels);
    float *gamma = allocate(channels), *beta = allocate(channels);
    for (int c = 0; c < channels; ++c) {
        mean[c] = sample(c, 51);
        var[c] = 0.5f + fabsf(sample(c, 17));
        gamma[c] = sample(c, 9);
        beta[c] = sample(c, 10);
    }
    require(!fast_batchnorm_prepare(scale, offset, channels, mean, var, gamma, beta, 1e-5f),
            "BN prepare status", 0);
    require(!fast_batchnorm_apply(parent + count, dst + 16 + count, 1, side, side,
                                  channels, scale, offset), "BN apply status", 0);
    for (size_t i = 0; i < count; ++i) {
        size_t c = i / ((size_t)side * side * 16) * 16 + i % 16;
        double expected = beta[c] + gamma[c] * (sample(i, 29) - (double)mean[c]) /
                                   sqrt(var[c] + 1e-5);
        require(fabs(dst[16 + count + i] - expected) <= 5e-7, "BN value", i);
        require(parent[i] == sample(i, 11) && parent[count + i] == sample(i, 29),
                "unchanged source slices", i);
        require(dst[16 + i] == sample(i, 11) && dst[16 + 2 * count + i] == sum[16 + i],
                "unchanged destination slices", i);
    }
    check_guards(dst, 3 * count);
    _mm_free(beta);
    _mm_free(gamma);
    _mm_free(var);
    _mm_free(mean);
    _mm_free(offset);
    _mm_free(scale);
    _mm_free(sum);
    _mm_free(dst);
    _mm_free(parent);
}

int main(int argc, char **argv)
{
    if (argc == 2 && strcmp(argv[1], "--small") == 0) {
        upconcat(8, 512, 256);
        upconcat(10, 256, 128);
        views(8, 32);
        views(10, 64);
        views(8, 128);
        views(10, 256);
        puts("Reduced upconcat, concat, residual and prepared BN cases passed");
        return 0;
    }
    if (argc != 1) return 2;
    const int images[] = {640, 1024, 2048};
    for (size_t i = 0; i < sizeof(images) / sizeof(images[0]); ++i) {
        int side = images[i];
        upconcat(side / 32, 512, 256);
        upconcat(side / 16, 256, 128);
        views(side / 4, 32);
        views(side / 8, 64);
        views(side / 16, 128);
        views(side / 32, 256);
        printf("YOLOv8s %d: upconcat, concat, residual and prepared BN passed\n", side);
    }
    return 0;
}
