#include "chw32.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

static size_t idx(int h,int w,int y,int x,int c) {
    return ((size_t)(c/32)*h*w+y*w+x)*32+c%32;
}
static void require(int ok, const char *test) {
    if (!ok) { fprintf(stderr, "CHW32 failure: %s\n", test); exit(1); }
}
static void check_prepare_bn(float *scale, float *shift) {
    enum { C = 33 };
    float mean[C], variance[C], gamma[C], beta[C], bias[C];
    for (int c=0; c<C; ++c) {
        mean[c] = (c-10)*0.1f;
        variance[c] = 0.5f+c*0.03f;
        gamma[c] = (c-12)*0.1f;
        beta[c] = c*0.05f;
        bias[c] = (c-20)*0.02f;
    }
    for (int with_bias=0; with_bias<=1; ++with_bias) {
        chw32_prepare_bn(mean,variance,gamma,beta,with_bias?bias:NULL,1e-5f,C,scale,shift);
        for (int c=0; c<C; ++c) {
            double want_scale = gamma[c]/sqrt((double)variance[c]+1e-5);
            double want_shift = beta[c]+((with_bias?bias[c]:0)-mean[c])*want_scale;
            require(fabs(scale[c]-want_scale)<2e-6 && fabs(shift[c]-want_shift)<2e-6,
                    "BatchNorm coefficient preparation");
        }
        for (int c=C; c<64; ++c)
            require(scale[c]==0 && shift[c]==0,"BatchNorm coefficient padding");
    }
}

static void check_pool_boundary(void) {
    enum { H = 32, W = 32, C = 32, N = H * W * C };
    float *input = _mm_malloc(N * sizeof(float), 64);
    float *output = _mm_malloc(N * sizeof(float), 64);
    require(input && output, "pool boundary allocation");
    for (int i = 0; i < N; ++i) input[i] = (i % 113 - 73) * 0.125f;

    for (int threads = 1; threads <= 8; threads *= 2) {
        chw32_maxpool5(input, H, W, C, output, threads);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x)
            for (int c = 0; c < C; ++c) {
                float expected = -INFINITY;
                for (int yy = y - 2; yy <= y + 2; ++yy)
                    for (int xx = x - 2; xx <= x + 2; ++xx)
                        if (yy >= 0 && yy < H && xx >= 0 && xx < W)
                            expected = fmaxf(expected, input[idx(H, W, yy, xx, c)]);
                require(output[idx(H, W, y, x, c)] == expected, "32x32 pool boundary");
            }
    }
    _mm_free(input);
    _mm_free(output);
}

int main(void) {
    enum { H=7, W=11, C=64, P=H*W*C };
    float *a=_mm_malloc(P*4,64), *b=_mm_malloc(P*4,64);
    float *s=_mm_malloc(4*P*4,64), *d=_mm_malloc(8*P*4,64);
    float *scale=_mm_malloc(C*4,64), *shift=_mm_malloc(C*4,64);
    require(a && b && s && d && scale && shift, "allocation");
    check_prepare_bn(scale,shift);
    check_pool_boundary();
    for (int i=0;i<P;++i) { a[i]=(float)(i%127-125); b[i]=(float)(i%27-6); }
    for (int i=0;i<4*P;++i) s[i]=(float)(i%129-67);
    for (int i=0;i<C;++i) { scale[i]=i/32.0f; shift[i]=i%7-2; }
    for (int t=1;t<=8;t*=2) {
        chw32_view v[2];
        require(chw32_split(a,H,W,C,32,v)==0 && v[0].data==a &&
                v[1].data==a+P/2 && v[0].channels==32 && v[1].channels==32,"split");
        require(chw32_split(a,H,W,C,31,v)!=0,"split rejects unaligned offset");
        chw32_concat(v,2,H,W,d,t);
        require(!memcmp(a,d,P*4),"concat");
        chw32_upsample2(a,H,W,C,d,t);
        for (int c=0;c<C;++c) for(int y=0;y<2*H;++y) for(int x=0;x<2*W;++x)
            require(d[idx(2*H,2*W,y,x,c)]==a[idx(H,W,y/2,x/2,c)],"upsample");
        chw32_upconcat2(a,H,W,C,s,C,d,t);
        for (int c=0;c<C;++c) for(int y=0;y<2*H;++y) for(int x=0;x<2*W;++x)
            require(d[idx(2*H,2*W,y,x,c)]==a[idx(H,W,y/2,x/2,c)],"upconcat");
        require(!memcmp(d+4*P,s,4*P*4),"upconcat skip");
        chw32_add(a,b,H,W,C,d,t);
        for (int i=0;i<P;++i) require(d[i]==a[i]+b[i],"add");
        chw32_add(d,b,H,W,C,d,t);
        for (int i=0;i<P;++i) require(d[i]==a[i]+b[i]+b[i],"in-place add");
        chw32_bn(a,H,W,C,scale,shift,d,t);
        for (int c=0;c<C;++c) for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
            size_t i=idx(H,W,y,x,c);
            require(d[i]==fmaf(a[i],scale[c],shift[c]),"BatchNorm");
        }
        chw32_silu(a,H,W,C,d,t);
        for (int i=0;i<P;++i) {
            double ref=a[i]/(1+exp(-(double)a[i]));
            require(fabs(d[i]-ref)<=1e-5+1e-4*fabs(ref),"SiLU");
        }
        chw32_maxpool5(a,H,W,C,d,t);
        for (int c=0;c<C;++c) for (int y=0;y<H;++y) for (int x=0;x<W;++x) {
            float ref=-INFINITY;
            for (int yy=y-2;yy<=y+2;++yy) for (int xx=x-2;xx<=x+2;++xx)
                if (yy>=0 && yy<H && xx>=0 && xx<W)
                    ref=fmaxf(ref,a[idx(H,W,yy,xx,c)]);
            require(d[idx(H,W,y,x,c)]==ref,"maxpool");
        }
    }
    _mm_free(a); _mm_free(b); _mm_free(s); _mm_free(d); _mm_free(scale); _mm_free(shift);
    puts("CHW32 memory edges PASS");
    return 0;
}
