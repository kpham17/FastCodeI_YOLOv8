#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "fused_conv.h"

static float *floats(size_t n) {
    float *p = _mm_malloc(n * sizeof(float), 64);
    if (!p) exit(2);
    return p;
}

/* The first output channel reads only the first input channel at every tap. */
static int check(int h, int w, int k, int stride, int threads) {
    int oh = (h - 1) / stride + 1, ow = (w - 1) / stride + 1;
    float *in = floats((size_t)h * w * 32);
    float *out = floats((size_t)oh * ow * 32);
    float *packed = floats((size_t)k * k * 1024);
    float *scale = floats(32), *shift = floats(32);
    for (int i = 0; i < h*w*32; ++i) in[i] = ((i/32)%7+1) * 0.25f;
    for (int i = 0; i < oh*ow*32; ++i) out[i] = NAN;
    for (int i = 0; i < k*k*1024; ++i) packed[i] = 0;
    for (int t = 0; t < k*k; ++t) packed[t * 512] = 0.25f;
    for (int c = 0; c < 32; ++c) {
        scale[c] = 1;
        shift[c] = c == 1 ? 100 : c == 2 ? -100 : 0;
    }
    if (k == 1) fused_conv_1x1_kernel_chw32(in,h,w,32,packed,scale,shift,32,out,threads);
    else fused_conv_3x3_kernel_chw32(in,h,w,32,packed,scale,shift,32,stride,out,threads);
    int ok = 1;
    for (int y = 0; y < oh; ++y) for (int x = 0; x < ow; ++x) {
        float sum = 0;
        for (int ky = 0; ky < k; ++ky) for (int kx = 0; kx < k; ++kx) {
            int yy = y*stride + ky - k/2, xx = x*stride + kx - k/2;
            if (yy >= 0 && yy < h && xx >= 0 && xx < w)
                sum += in[(yy*w+xx)*32] * 0.25f;
        }
        for (int c = 0; c < 32; ++c) {
            float z = c == 0 ? sum : shift[c];
            double expect = z / (1 + exp(-(double)z));
            float actual = out[(y*ow+x)*32+c];
            if (!(fabs(actual - expect) <= 1e-5 + 1e-4*fabs(expect))) {
                fprintf(stderr, "edge %dx%d k%d s%d threads%d (%d,%d,%d): %g vs %.9g\n",
                        h,w,k,stride,threads,y,x,c,actual,expect);
                ok = 0;
                goto done;
            }
        }
    }
done:
    _mm_free(in); _mm_free(out); _mm_free(packed); _mm_free(scale); _mm_free(shift);
    return ok;
}

int main(void) {
    for (int threads = 1; threads <= 8; threads *= 2) {
        for (int w = 1; w <= 27; ++w) {
            if (!check(1,w,1,1,threads) || !check(1,w,3,1,threads) ||
                !check(5,w,3,1,threads) || !check(5,w,3,2,threads))
                return EXIT_FAILURE;
        }
    }
    puts("CHW32 fused edges PASS");
    return EXIT_SUCCESS;
}
