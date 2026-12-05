#include <omp.h>
#include "chw32.h"
#include "memory_kernels_internal.h"
#include "residual_add.h"
#include "maxpool.h"

static int use_team(size_t floats, int threads) {
    return threads > 1 && floats >= 32768;
}

int chw32_split(const float *input, int h, int w, int c, int first, chw32_view out[2]) {
    if (!input || !out || h <= 0 || w <= 0 || first <= 0 ||
        first >= c || (first % 32) || (c % 32))
        return -1;
    out[0] = (chw32_view){input, first};
    out[1] = (chw32_view){input + (size_t)h * w * first, c - first};
    return 0;
}

void chw32_concat(const chw32_view *views, size_t count, int h, int w,
                  float *output, int threads) {
    const size_t pixels = (size_t)h * w;
    size_t blocks = 0;
    for (size_t i = 0; i < count; ++i) blocks += views[i].channels / 32;
    size_t cells = pixels * blocks;
    const int width = memory_width(cells <= 128);
    #pragma omp parallel num_threads(threads) if(use_team(cells * 32, threads))
    {
        const size_t team = omp_get_num_threads(), id = omp_get_thread_num();
        const size_t lo = 32 * (cells * id / team);
        const size_t hi = 32 * (cells * (id + 1) / team);
        size_t base = 0;
        for (size_t i = 0; i < count && base < hi; ++i) {
            const size_t end = base + pixels * views[i].channels;
            const size_t first = lo > base ? lo : base;
            const size_t last = hi < end ? hi : end;
            if (first < last)
                memory_copy(output + first, views[i].data + (first - base), last - first, width);
            base = end;
        }
    }
}

/* The CHW16 kernel's quad store, with two vectors per CHW32 pixel. */
#define UPSAMPLE_ROW(NAME,TARGET,VEC,LOAD,STORE,V)                                      \
TARGET static void NAME(const float *src, float *dst, int w) {                         \
    const ptrdiff_t row = (ptrdiff_t)w * 64;                                           \
    for (int x = 0; x < w; ++x, src += 32, dst += 64)                                  \
        for (int lane = 0; lane < 32; lane += V) {                                     \
            VEC value = LOAD(src + lane);                                             \
            STORE(dst + lane, value);                                                 \
            STORE(dst + 32 + lane, value);                                            \
            STORE(dst + row + lane, value);                                           \
            STORE(dst + row + 32 + lane, value);                                      \
        }                                                                             \
}
UPSAMPLE_ROW(upsample_row_zmm,MEMORY_TARGET5,__m512,_mm512_loadu_ps,_mm512_storeu_ps,16)
UPSAMPLE_ROW(upsample_row_ymm,MEMORY_TARGET2,__m256,_mm256_loadu_ps,_mm256_storeu_ps,8)
#undef UPSAMPLE_ROW

void chw32_upconcat2(const float *input, int h, int w, int c, const float *skip,
                     int skip_c, float *output, int threads) {
    const size_t rows = (size_t)h * (chw32_channels(c) / 32);
    const size_t in_row = (size_t)w * 32, skip_row = 2 * in_row;
    const size_t skip_rows = (size_t)2 * h * (skip_c / 32);
    const size_t up_count = rows * in_row * 4;
    const size_t skip_count = skip_rows * skip_row;
    const int width = memory_width(up_count + skip_count <= 1024);
    #pragma omp parallel num_threads(threads) if(use_team(up_count + skip_count, threads))
    {
        #pragma omp for schedule(static) nowait
        for (size_t r = 0; r < rows; ++r) {
            const float *src = input + r * in_row;
            float *dst = output + r * in_row * 4;
            if (width == 16) upsample_row_zmm(src, dst, w);
            else upsample_row_ymm(src, dst, w);
        }
        #pragma omp for schedule(static) nowait
        for (size_t r = 0; r < skip_rows; ++r) {
            size_t offset = r * skip_row;
            memory_copy(output + up_count + offset, skip + offset, skip_row, width);
        }
    }
}

void chw32_upsample2(const float *input, int h, int w, int c, float *output, int threads) {
    chw32_upconcat2(input, h, w, c, NULL, 0, output, threads);
}

void chw32_add(const float *a, const float *b, int h, int w, int c,
               float *output, int threads) {
    const size_t cells = (size_t)h * w * (chw32_channels(c) / 32);
    #pragma omp parallel num_threads(threads) if(use_team(cells * 32, threads))
    {
        const size_t team = omp_get_num_threads(), id = omp_get_thread_num();
        const size_t start = cells * id / team, end = cells * (id + 1) / team;
        const size_t off = start * 32, n = (end - start) * 32;
        if (n)
            residual_add(output + off, n, a + off, n, b + off, n, 1, end - start, 32);
    }
}

void chw32_bn(const float *input, int h, int w, int c, const float *scale,
              const float *shift, float *output, int threads) {
    const int row_tile = 8;
    const int tiles = (h + row_tile - 1) / row_tile;
    const int blocks = chw32_channels(c) / 32;
    #pragma omp parallel for schedule(static) num_threads(threads) \
        if(use_team((size_t)h * w * blocks * 32, threads))
    for (int task = 0; task < blocks * tiles; ++task) {
        const int block = task / tiles, y = (task % tiles) * row_tile;
        const size_t off = ((size_t)block * h + y) * w * 32;
        const int rows = h - y < row_tile ? h - y : row_tile;
        const __m512 s0 = _mm512_load_ps(scale + block * 32);
        const __m512 s1 = _mm512_load_ps(scale + block * 32 + 16);
        const __m512 b0 = _mm512_load_ps(shift + block * 32);
        const __m512 b1 = _mm512_load_ps(shift + block * 32 + 16);
        for (size_t i = off; i < off + (size_t)rows * w * 32; i += 32) {
            _mm512_store_ps(output + i, _mm512_fmadd_ps(_mm512_load_ps(input + i),s0,b0));
            _mm512_store_ps(output + i+16, _mm512_fmadd_ps(_mm512_load_ps(input + i+16),s1,b1));
        }
    }
}

static void maxpool_edge(const float *in, float *out, int h, int w, int y, int x) {
    const int top = y > 1 ? y - 2 : 0, left = x > 1 ? x - 2 : 0;
    const int bottom = y + 3 < h ? y + 3 : h, right = x + 3 < w ? x + 3 : w;
    __m512 lo = _mm512_set1_ps(-INFINITY), hi = lo;
    for (int j = top; j < bottom; ++j)
        for (int i = left; i < right; ++i) {
            const float *p = in + ((size_t)j * w + i) * 32;
            lo = _mm512_max_ps(lo, _mm512_load_ps(p));
            hi = _mm512_max_ps(hi, _mm512_load_ps(p + 16));
        }
    _mm512_store_ps(out, lo);
    _mm512_store_ps(out + 16, hi);
}

void chw32_maxpool5(const float *input, int h, int w, int c, float *output, int threads) {
    const int blocks = chw32_channels(c) / 32;
    const int full_tiles = h >= 9 ? (h - 4) / 5 : 0;
    const int tiles = full_tiles ? full_tiles + 2 : 1;
    #pragma omp parallel for schedule(static) num_threads(threads) \
        if(threads > 1 && (size_t)h * w * blocks >= 256)
    for (int task = 0; task < blocks * tiles; ++task) {
        const int block = task / tiles, tile = task % tiles;
        const int y = tile == 0 ? 0 : 2 + (tile - 1) * 5;
        const size_t base = (size_t)block * h * w * 32;
        const float *in = input + base;
        float *out = output + base;
        const int ylimit = !full_tiles || tile == tiles - 1 ? h :
                           tile == 0 ? 2 : y + 5;
        int x = 0;
        while (x < w) {
            if (y >= 2 && y + 6 < h && x >= 2 && x + 6 < w) {
                const float *source = in + ((size_t)(y-2) * w + x-2) * 32;
                float *dest = out + ((size_t)y * w + x) * 32;
                maxpool_tile_5x5_avx512(source, dest, w * 32, w * 32, 32);
                maxpool_tile_5x5_avx512(source + 16, dest + 16, w * 32, w * 32, 32);
                x += 5;
            } else {
                for (int j = y; j < ylimit; ++j)
                    maxpool_edge(in, out + ((size_t)j * w + x) * 32, h, w, j, x);
                ++x;
            }
        }
    }
}
