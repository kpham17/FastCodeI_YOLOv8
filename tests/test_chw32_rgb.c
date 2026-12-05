#define _GNU_SOURCE
#include "chw32.h"

#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static int check(int pixels) {
    const size_t bytes=(size_t)pixels*3*sizeof(float);
    const size_t page=(size_t)sysconf(_SC_PAGESIZE);
    const size_t length=(bytes+page-1)/page*page;
    unsigned char *map=mmap(NULL,length+page,PROT_READ|PROT_WRITE,
                            MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (map==MAP_FAILED || mprotect(map+length,page,PROT_NONE)) return 1;
    float *in=(float *)(map+length-bytes);
    float *actual=_mm_malloc((size_t)pixels*128,64);
    float *expect=_mm_malloc((size_t)pixels*128,64);
    if (!actual || !expect) return 1;
    for (int i=0;i<3*pixels;++i) {
        const uint32_t values[]={0x80000000u,0x7fc01234u,0xff800000u,0x3f800000u,0u};
        memcpy(in+i,values+i%5,sizeof(*in));
    }
    chw32_pack_rgb(in,1,pixels,expect);
    int fail=0;
    for (int t=1;t<=8;t*=2) {
        memset(actual,0xff,(size_t)pixels*128);
        chw32_pack_rgb_omp(in,1,pixels,actual,t);
        if (memcmp(actual,expect,(size_t)pixels*128)) fail=1;
    }
    _mm_free(actual);
    _mm_free(expect);
    munmap(map,length+page);
    return fail;
}

static int check_stem(int h,int w) {
    const size_t pixels=(size_t)h*w, out_pixels=(size_t)((h+1)/2)*((w+1)/2);
    float *rgb=malloc(pixels*3*sizeof(float));
    float *input=_mm_malloc(pixels*128,64);
    float *a=_mm_malloc(out_pixels*128,64), *b=_mm_malloc(out_pixels*128,64);
    float *packed=_mm_malloc(32u*32u*9u*sizeof(float),64);
    float *scale=_mm_malloc(32*sizeof(float),64), *shift=_mm_malloc(32*sizeof(float),64);
    float raw[32*3*9];
    if (!rgb || !input || !a || !b || !packed || !scale || !shift) return 1;
    for (size_t i=0;i<pixels*3;++i) rgb[i]=(i%37)*0.02f;
    for (size_t i=0;i<sizeof(raw)/sizeof(*raw);++i) raw[i]=(i%43)*0.008f-0.2f;
    for (int i=0;i<32;++i) { scale[i]=0.2f+i*0.02f; shift[i]=-0.1f+i*0.025f; }
    chw32_pack_weights(raw,3,32,3,packed);
    chw32_pack_rgb(rgb,h,w,input);
    int fail=0;
    for (int t=1;t<=8;t*=2) {
        chw32_conv(input,h,w,3,packed,32,3,2,scale,shift,a,t);
        chw32_stem_rgb(rgb,h,w,packed,scale,shift,b,t);
        if (memcmp(a,b,out_pixels*128)) fail=1;
    }
    _mm_free(input);
    _mm_free(a);
    _mm_free(b);
    _mm_free(packed);
    _mm_free(scale);
    _mm_free(shift);
    free(rgb);
    return fail;
}

int main(void) {
    if (check(1) || check(63) || check(8199)) return EXIT_FAILURE;
    if (check_stem(1,1) || check_stem(7,23) || check_stem(65,87)) return EXIT_FAILURE;
    puts("RGB packing and RGB stem bitwise and guard page PASS");
    return EXIT_SUCCESS;
}
