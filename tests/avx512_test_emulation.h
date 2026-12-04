#ifndef FASTCODE_AVX512_TEST_EMULATION_H
#define FASTCODE_AVX512_TEST_EMULATION_H

/* Force-include only in correctness builds on machines without AVX-512.
 * Execute the kernel's original loops and pointer accesses in C. */
#include <immintrin.h>
#include <math.h>
#include <string.h>

typedef struct { float lane[16]; } test_zmm;

static inline test_zmm test_set1(float x)
{
    test_zmm result;
    for (int i = 0; i < 16; ++i) result.lane[i] = x;
    return result;
}

static inline test_zmm test_load(const float *p)
{
    test_zmm result;
    memcpy(result.lane, p, sizeof(result.lane));
    return result;
}

static inline void test_mask_store(float *p, __mmask16 mask, test_zmm x)
{
    for (int i = 0; i < 16; ++i)
        if (mask & (1u << i)) p[i] = x.lane[i];
}

static inline test_zmm test_mask_fma(test_zmm a, test_zmm b, test_zmm acc,
                                     __mmask16 mask)
{
    for (int i = 0; i < 16; ++i)
        if (mask & (1u << i))
            acc.lane[i] = fmaf(a.lane[i], b.lane[i], acc.lane[i]);
    return acc;
}

static inline test_zmm test_max(test_zmm a, test_zmm b)
{
    for (int i = 0; i < 16; ++i)
        a.lane[i] = a.lane[i] > b.lane[i] ? a.lane[i] : b.lane[i];
    return a;
}

static inline test_zmm test_add(test_zmm a, test_zmm b)
{
    for (int i = 0; i < 16; ++i) a.lane[i] += b.lane[i];
    return a;
}

#define __m512 test_zmm
#define _mm512_setzero_ps() test_set1(0.0f)
#define _mm512_set1_ps(x) test_set1(x)
#define _mm512_load_ps(p) test_load(p)
#define _mm512_loadu_ps(p) test_load(p)
#define _mm512_store_ps(p, x) test_mask_store(p, 0xffffu, x)
#define _mm512_storeu_ps(p, x) test_mask_store(p, 0xffffu, x)
#define _mm512_mask_storeu_ps(p, m, x) test_mask_store(p, m, x)
#define _mm512_fmadd_ps(a, b, c) test_mask_fma(a, b, c, 0xffffu)
#define _mm512_mask3_fmadd_ps(a, b, c, m) test_mask_fma(a, b, c, m)
#define _mm512_max_ps(a, b) test_max(a, b)
#define _mm512_add_ps(a, b) test_add(a, b)

#endif
