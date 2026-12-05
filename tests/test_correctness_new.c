#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../include/conv2D_threaded_L1.h"
#include "../include/silu.h"

#define CHECK(condition, message)                                      \
    do {                                                               \
        if (!(condition)) {                                            \
            fprintf(stderr, "FAIL: %s (line %d)\n", message, __LINE__); \
            return 1;                                                  \
        }                                                              \
    } while (0)

static float test_value(int i)
{
    return (float)((i * 17) % 23 - 11) * 0.025f;
}

static int close_enough(float actual, float expected, float atol, float rtol)
{
    int ok = isfinite(actual) &&
             fabsf(actual - expected) <= atol + rtol * fabsf(expected);
    if (!ok) {
        fprintf(stderr, "Mismatch: actual=%f expected=%f (diff=%f)\n",
                actual, expected, fabsf(actual - expected));
    }
    return ok;
}

/* Convert NHWC [H, W, C] -> CHW16 [C/16, H, W, 16] */
static void nhwc_to_chw16(const float *src, float *dst, int H, int W, int C)
{
    const int blocks = C >> 4;
    const int hw = H * W;
    for (int b = 0; b < blocks; ++b) {
        for (int p = 0; p < hw; ++p) {
            for (int c = 0; c < 16; ++c) {
                dst[(b * hw + p) * 16 + c] = src[p * C + (b * 16 + c)];
            }
        }
    }
}

/* Pack 1x1 weights from [IC, OC] -> [OC/16, IC/16, 16(ic), 16(oc)] */
static void pack_kernel_1x1(const float *src, float *dst, int IC, int OC)
{
    const int in_blocks = IC >> 4;
    const int out_blocks = OC >> 4;
    for (int ob = 0; ob < out_blocks; ++ob) {
        for (int ib = 0; ib < in_blocks; ++ib) {
            for (int ic = 0; ic < 16; ++ic) {
                for (int oc = 0; oc < 16; ++oc) {
                    const int src_idx = (ib * 16 + ic) * OC + (ob * 16 + oc);
                    const int dst_idx = ((ob * in_blocks + ib) * 16 + ic) * 16 + oc;
                    dst[dst_idx] = src[src_idx];
                }
            }
        }
    }
}

/* Pack 3x3 weights from [3(kh), 3(kw), IC, OC] -> [OC/16, IC/16, 9(kh*3+kw), 16(ic), 16(oc)] */
static void pack_kernel_3x3(const float *src, float *dst, int IC, int OC)
{
    const int in_blocks = IC >> 4;
    const int out_blocks = OC >> 4;
    for (int ob = 0; ob < out_blocks; ++ob) {
        for (int ib = 0; ib < in_blocks; ++ib) {
            for (int tap = 0; tap < 9; ++tap) {
                for (int ic = 0; ic < 16; ++ic) {
                    for (int oc = 0; oc < 16; ++oc) {
                        const int src_idx = ((tap * IC) + (ib * 16 + ic)) * OC + (ob * 16 + oc);
                        const int dst_idx = (((ob * in_blocks + ib) * 9 + tap) * 16 + ic) * 16 + oc;
                        dst[dst_idx] = src[src_idx];
                    }
                }
            }
        }
    }
}

static int test_silu(void)
{
    const int H = 1, W = 7, C = 16;
    const int count = H * W * C;
    float *input = (float *)_mm_malloc(count * sizeof(float), 64);
    float *actual = (float *)_mm_malloc(count * sizeof(float), 64);

    CHECK(input != NULL && actual != NULL, "allocate SiLU buffers");

    for (int i = 0; i < count; ++i) {
        input[i] = -6.0f + 12.0f * (float)i / (float)(count - 1);
    }

    taylor_SILU(input, H, W, C, actual);

    for (int i = 0; i < count; ++i) {
        const float x = input[i];
        const float expected = x / (1.0f + expf(-x));
        CHECK(close_enough(actual[i], expected, 0.025f, 0.02f),
              "SiLU differs from scalar reference");
    }

    printf("SiLU done\n");
    _mm_free(actual);
    _mm_free(input);
    return 0;
}

static int run_1x1_case(int H, int W, int IC, int OC, int num_threads)
{
    const int pixels = H * W;
    float *in_nhwc = (float *)_mm_malloc((size_t)pixels * IC * sizeof(float), 64);
    float *in_chw16 = (float *)_mm_malloc((size_t)pixels * IC * sizeof(float), 64);
    float *kernel_raw = (float *)_mm_malloc((size_t)IC * OC * sizeof(float), 64);
    float *kernel_packed = (float *)_mm_malloc((size_t)IC * OC * sizeof(float), 64);
    float *actual_chw16 = (float *)_mm_malloc((size_t)pixels * OC * sizeof(float), 64);

    CHECK(in_nhwc && in_chw16 && kernel_raw && kernel_packed && actual_chw16,
          "allocate 1x1 buffers");

    for (int i = 0; i < pixels * IC; ++i) in_nhwc[i] = test_value(i);
    for (int i = 0; i < IC * OC; ++i) kernel_raw[i] = test_value(i + 3);
    memset(actual_chw16, 0x7F, (size_t)pixels * OC * sizeof(float));

    nhwc_to_chw16(in_nhwc, in_chw16, H, W, IC);
    pack_kernel_1x1(kernel_raw, kernel_packed, IC, OC);

    conv_1x1_stride1_chwc_yolov8l_flat_6x32_omp(
        in_chw16, H, W, IC, kernel_packed, OC, actual_chw16, num_threads);

    for (int p = 0; p < pixels; ++p) {
        for (int oc = 0; oc < OC; ++oc) {
            float expected = 0.0f;
            for (int ic = 0; ic < IC; ++ic) {
                expected += in_nhwc[p * IC + ic] * kernel_raw[ic * OC + oc];
            }
            const int ob = oc >> 4;
            const int oc_sub = oc & 15;
            const float actual = actual_chw16[(ob * pixels + p) * 16 + oc_sub];
            CHECK(close_enough(actual, expected, 0.002f, 0.002f),
                  "1x1 convolution differs from scalar reference");
        }
    }

    _mm_free(actual_chw16);
    _mm_free(kernel_packed);
    _mm_free(kernel_raw);
    _mm_free(in_chw16);
    _mm_free(in_nhwc);
    return 0;
}

static int test_conv_1x1(void)
{
    /* Square YOLO dimensions guarantee (H * W) % 6 == 4; test both single & multi ib_tile (8) */
    CHECK(run_1x1_case(20, 20, 64, 64, 4) == 0, "1x1 20x20 IC=64 OC=64");
    CHECK(run_1x1_case(40, 40, 256, 128, 8) == 0, "1x1 40x40 IC=256 OC=128");
    printf("Conv 1x1 done\n");
    return 0;
}

static int run_3x3_case(int H, int W, int IC, int OC, int stride, int num_threads)
{
    const int out_H = (H - 1) / stride + 1;
    const int out_W = (W - 1) / stride + 1;
    const int in_pixels = H * W;
    const int out_pixels = out_H * out_W;
    const int kernel_count = 9 * IC * OC;

    float *in_nhwc = (float *)_mm_malloc((size_t)in_pixels * IC * sizeof(float), 64);
    float *in_chw16 = (float *)_mm_malloc((size_t)in_pixels * IC * sizeof(float), 64);
    float *kernel_raw = (float *)_mm_malloc((size_t)kernel_count * sizeof(float), 64);
    float *kernel_packed = (float *)_mm_malloc((size_t)kernel_count * sizeof(float), 64);
    float *actual_chw16 = (float *)_mm_malloc((size_t)out_pixels * OC * sizeof(float), 64);

    CHECK(in_nhwc && in_chw16 && kernel_raw && kernel_packed && actual_chw16,
          "allocate 3x3 buffers");

    for (int i = 0; i < in_pixels * IC; ++i) in_nhwc[i] = test_value(i + 5);
    for (int i = 0; i < kernel_count; ++i) kernel_raw[i] = test_value(i + 9);
    memset(actual_chw16, 0x7F, (size_t)out_pixels * OC * sizeof(float));

    nhwc_to_chw16(in_nhwc, in_chw16, H, W, IC);
    pack_kernel_3x3(kernel_raw, kernel_packed, IC, OC);

    conv_3x3(in_chw16, H, W, IC, kernel_packed, OC, stride, actual_chw16, num_threads);

    for (int oh = 0; oh < out_H; ++oh) {
        for (int ow = 0; ow < out_W; ++ow) {
            const int out_p = oh * out_W + ow;
            for (int oc = 0; oc < OC; ++oc) {
                float expected = 0.0f;
                for (int kh = 0; kh < 3; ++kh) {
                    const int ih = oh * stride + kh - 1;
                    if (ih < 0 || ih >= H) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        const int iw = ow * stride + kw - 1;
                        if (iw < 0 || iw >= W) continue;

                        const int tap = kh * 3 + kw;
                        for (int ic = 0; ic < IC; ++ic) {
                            const int in_idx = (ih * W + iw) * IC + ic;
                            const int k_idx = (tap * IC + ic) * OC + oc;
                            expected += in_nhwc[in_idx] * kernel_raw[k_idx];
                        }
                    }
                }

                const int ob = oc >> 4;
                const int oc_sub = oc & 15;
                const float actual = actual_chw16[(ob * out_pixels + out_p) * 16 + oc_sub];
                CHECK(close_enough(actual, expected, 0.003f, 0.003f),
                      "3x3 convolution differs from scalar reference");
            }
        }
    }

    _mm_free(actual_chw16);
    _mm_free(kernel_packed);
    _mm_free(kernel_raw);
    _mm_free(in_chw16);
    _mm_free(in_nhwc);
    return 0;
}

static int test_conv_3x3(void)
{
    /* Case 1: stride=1, single strip (W=20 < 36), rem=2 */
    CHECK(run_3x3_case(20, 20, 64, 64, 1, 4) == 0, "3x3 stride=1 20x20 (rem=2, 1 strip)");
    /* Case 2: stride=1, multi-strip (W=40 > 36), exercises strip_idx > 0 + rem=4 */
    CHECK(run_3x3_case(40, 40, 64, 64, 1, 8) == 0, "3x3 stride=1 40x40 (rem=4, 2 strips)");
    /* Case 3: stride=2, multi-strip (out_W=20 > 12), rem=2 */
    CHECK(run_3x3_case(40, 40, 64, 64, 2, 4) == 0, "3x3 stride=2 40x40->20x20 (rem=2)");
    /* Case 4: stride=2, multi-strip (out_W=40 > 12), rem=4 */
    CHECK(run_3x3_case(80, 80, 32, 64, 2, 8) == 0, "3x3 stride=2 80x80->40x40 (rem=4)");

    printf("Conv 3x3 done\n");
    return 0;
}

int main(void)
{
    CHECK(test_silu() == 0, "SiLU test");
    CHECK(test_conv_1x1() == 0, "1x1 convolution test");
    CHECK(test_conv_3x3() == 0, "3x3 convolution test");

    puts("All enabled correctness tests passed.");
    return 0;
}