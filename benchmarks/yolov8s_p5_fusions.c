#define _GNU_SOURCE
#include "chw32.h"
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum operation { CONV1, CONV3, UPJOIN, RGB_STEM };
static const char *names[] = {"conv1_bn_silu", "conv3_bn_silu", "upconcat", "rgb_stem"};

typedef struct {
    int h, c, skip_c, k, threads;
    float *input, *weights, *skip, *scale, *shift, *scratch, *standalone, *fused;
    size_t count, spare, bytes_avoided;
} fixture;

static float *buffer(size_t count) {
    float *p = _mm_malloc(count * sizeof(float), 64);
    if (!p) { perror("fixture allocation"); exit(2); }
    for (size_t i = 0; i < count; ++i) p[i] = ((int)(i % 31) - 15) * 0.005f;
    return p;
}

static double ms(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &t)) exit(2);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static fixture create(enum operation op, int side, int threads) {
    fixture f = {.threads=threads};
    if (op == UPJOIN) {
        f.h = side/32;
        f.c = 256;
        f.skip_c = 128;
        f.spare = (size_t)4*f.h*f.h*f.c;
        f.count = (size_t)4*f.h*f.h*(f.c+f.skip_c);
        f.input = buffer((size_t)f.h*f.h*f.c);
        f.skip = buffer((size_t)4*f.h*f.h*f.skip_c);
    } else {
        const int stem = op == RGB_STEM;
        f.h = stem ? side : side/16;
        f.c = stem ? 32 : 128;
        f.k = op == CONV1 ? 1 : 3;
        const int ci = stem ? 3 : f.c;
        f.count = stem ? (size_t)f.h*f.h/4*f.c : (size_t)f.h*f.h*f.c;
        f.spare = stem ? (size_t)f.h*f.h*32 : f.count;
        f.input = buffer((size_t)f.h*f.h*ci);
        f.weights = buffer((size_t)f.c*f.k*f.k*chw32_channels(ci));
        float *oihw = buffer((size_t)ci*f.c*f.k*f.k);
        chw32_pack_weights(oihw,ci,f.c,f.k,f.weights);
        _mm_free(oihw);
        f.scale = buffer(f.c);
        f.shift = buffer(f.c);
        for (int c=0; c<f.c; ++c) { f.scale[c] += 1; f.shift[c] += 0.2f; }
    }
    f.scratch = buffer(f.spare);
    f.standalone = buffer(f.count);
    f.fused = buffer(f.count);
    // Two read/write sweeps for BN+SiLU, one read/write sweep for upsample/concat,
    // or the exact packed RGB write and RGB input read.
    f.bytes_avoided = op == UPJOIN ? 2*f.spare*sizeof(float)
        : op == RGB_STEM ? (size_t)f.h*f.h*35*sizeof(float) : 4*f.spare*sizeof(float);
    return f;
}

static void invoke(fixture *f, enum operation op, int fused) {
    const int h=f->h, c=f->c, t=f->threads;
    if (op == UPJOIN) {
        if (fused) {
            chw32_upconcat2(f->input,h,h,c,f->skip,f->skip_c,f->fused,t);
        } else {
            chw32_upsample2(f->input,h,h,c,f->scratch,t);
            const chw32_view inputs[] = {{f->scratch,c},{f->skip,f->skip_c}};
            chw32_concat(inputs,2,2*h,2*h,f->standalone,t);
        }
    } else if (op == RGB_STEM) {
        if (fused) {
            chw32_stem_rgb(f->input,h,h,f->weights,f->scale,f->shift,f->fused,t);
        } else {
            chw32_pack_rgb_omp(f->input,h,h,f->scratch,t);
            chw32_conv(f->scratch,h,h,3,f->weights,c,3,2,f->scale,f->shift,f->standalone,t);
        }
    } else if (fused) {
        chw32_conv(f->input,h,h,c,f->weights,c,f->k,1,f->scale,f->shift,f->fused,t);
    } else {
        chw32_conv(f->input,h,h,c,f->weights,c,f->k,1,NULL,NULL,f->scratch,t);
        chw32_bn(f->scratch,h,h,c,f->scale,f->shift,f->scratch,t);
        chw32_silu(f->scratch,h,h,c,f->standalone,t);
    }
}

static int verify(fixture *f, enum operation op) {
    for (size_t i=0; i<f->count; ++i) {
        float tolerance = op == UPJOIN ? 0 : 0.00004f+0.0001f*fabsf(f->standalone[i]);
        if (!isfinite(f->fused[i]) || fabsf(f->fused[i]-f->standalone[i]) > tolerance) {
            fprintf(stderr,"%s differs at output %zu: %.9g vs %.9g\n",
                    names[op],i,f->fused[i],f->standalone[i]);
            return 0;
        }
    }
    return 1;
}

static int split_only(int side, int threads) {
    const int h=side/8, c=128;
    const size_t count=(size_t)h*h*c;
    float *input=buffer(count), *copy=buffer(count);
    chw32_view views[2];
    for (int i=0; i<3; ++i) {
        if (chw32_split(input,h,h,c,c/2,views)) return 1;
        chw32_concat(views,2,h,h,copy,threads);
    }
    if (views[0].data!=input || views[1].data!=input+count/2 ||
        memcmp(input,copy,count*sizeof(float))) return 1;
    for (int i=0; i<15; ++i) {
        double times[2];
        for (int j=0; j<2; ++j) {
            const int fused=(i+j)%2;
            const int repeats=fused ? 4096 : 1;
            const double start=ms();
            for (int n=0; n<repeats; ++n) {
                if (chw32_split(input,h,h,c,c/2,views)) return 1;
                if (!fused) chw32_concat(views,2,h,h,copy,threads);
            }
            times[fused]=(ms()-start)/repeats;
        }
        printf("%d,%d,zero_copy_split,%d,%.9f,%.9f,%zu,%zu\\n",side,threads,i,
               times[1],times[0],2*count*sizeof(float),count*sizeof(float));
    }
    _mm_free(input); _mm_free(copy);
    return 0;
}

int main(int argc, char **argv) {
    const int side=argc >= 3 ? atoi(argv[1]) : 0;
    const int threads=argc >= 3 ? atoi(argv[2]) : 0;
    if ((side!=640 && side!=1024 && side!=2048) ||
        (threads!=1 && threads!=2 && threads!=4 && threads!=8)) return 2;
    puts("size,threads,pair,trial,fused_ms,standalone_ms,logical_bytes_avoided,temp_bytes_avoided");
    if (argc == 4 && strcmp(argv[3],"--split-only")==0) return split_only(side,threads);
    if (argc != 3) return 2;
    for (int k=CONV1; k<=RGB_STEM; ++k) {
        const enum operation op=k;
        fixture f=create(op,side,threads);
        for (int warm=0; warm<3; ++warm) {
            invoke(&f,op,0);
            invoke(&f,op,1);
        }
        if (!verify(&f,op)) return 1;
        for (int trial=0; trial<15; ++trial) {
            double elapsed[2];
            for (int j=0; j<2; ++j) {
                const int fused=(trial+j)%2;
                const double start=ms();
                invoke(&f,op,fused);
                elapsed[fused]=ms()-start;
            }
            printf("%d,%d,%s,%d,%.9f,%.9f,%zu,%zu\n",side,threads,names[op],trial,
                   elapsed[1],elapsed[0],f.bytes_avoided,f.spare*sizeof(float));
        }
        _mm_free(f.input); _mm_free(f.weights); _mm_free(f.skip);
        _mm_free(f.scale); _mm_free(f.shift); _mm_free(f.scratch);
        _mm_free(f.standalone); _mm_free(f.fused);
    }
}
