#define _GNU_SOURCE
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { FMA_ITERS = 400000, FMA_CHAINS = 12 };
static double now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC_RAW,&t)) exit(2);
    return t.tv_sec+t.tv_nsec*1e-9;
}
static __attribute__((noinline)) float fma_registers(void) {
    __asm__ volatile("" ::: "memory");
    __m512 acc[FMA_CHAINS], a=_mm512_set1_ps(0.99999f), b=_mm512_set1_ps(.001f);
    for (int j=0;j<FMA_CHAINS;++j) acc[j]=_mm512_set1_ps(1.0f+j);
    for (int i=0;i<FMA_ITERS;++i) {
        #pragma GCC unroll 12
        for (int j=0;j<FMA_CHAINS;++j) acc[j]=_mm512_fmadd_ps(acc[j],a,b);
    }
    __m512 sum=acc[0];
    for (int j=1;j<FMA_CHAINS;++j) sum=_mm512_add_ps(sum,acc[j]);
    return _mm512_reduce_add_ps(sum);
}
static __attribute__((noinline)) void copy_stream(float *restrict d,const float *restrict a,
                                                   size_t n) {
    for (size_t i=0;i<n;i+=16)
        _mm512_store_ps(d+i,_mm512_load_ps(a+i));
}
static __attribute__((noinline)) void add_stream(float *restrict d,const float *restrict a,
                                                  const float *restrict b,size_t n) {
    for (size_t i=0;i<n;i+=16)
        _mm512_store_ps(d+i,_mm512_add_ps(_mm512_load_ps(a+i),_mm512_load_ps(b+i)));
}
static void measure(const char *tier,int t,size_t bytes,int streams) {
    const size_t n=(bytes / (t*streams*sizeof(float))) & ~(size_t)15;
    const size_t span=n*sizeof(float);
    int repeats=(int)((512u<<20)/(span*t*streams));
    if (repeats<5) repeats=5;
    if (repeats>50000) repeats=50000;
    double best=0;
    for (int r=0;r<3;++r) {
        double start=0,elapsed=0;
        #pragma omp parallel num_threads(t) shared(start,elapsed)
        {
            float *a=_mm_malloc(span,64), *d=_mm_malloc(span,64);
            float *b=streams==3?_mm_malloc(span,64):NULL;
            if (!a || !d || (streams==3 && !b)) exit(2);
            for (size_t i=0;i<n;++i) { a[i]=i%11; d[i]=1; if (b) b[i]=i%31; }
            if (b) add_stream(d,a,b,n); else copy_stream(d,a,n);
            #pragma omp barrier
            #pragma omp master
            start=now();
            #pragma omp barrier
            for (int k=0;k<repeats;++k) {
                if (b) add_stream(d,a,b,n);
                else copy_stream(d,a,n);
                __asm__ volatile("" : : "r"(d) : "memory");
            }
            #pragma omp barrier
            #pragma omp master
            elapsed=now()-start;
            _mm_free(a); _mm_free(b); _mm_free(d);
        }
        double rate=(double)span*t*streams*repeats/elapsed/1e9;
        if(rate>best) best=rate;
    }
    printf("%s,%s,%d,%zu,%.5f\n",streams==3?"add":"copy",tier,t,span*t*streams,best);
}
int main(int argc,char **argv) {
    const int t=argc==2?atoi(argv[1]):0;
    if (t!=1 && t!=2 && t!=4 && t!=8) return 2;
    double best=0;
    for (int r=0;r<5;++r) {
        double start=0,elapsed=0;
        float checksum=0;
        #pragma omp parallel num_threads(t) reduction(+:checksum) shared(start,elapsed)
        {
            checksum+=fma_registers();
            #pragma omp barrier
            #pragma omp master
            start=now();
            #pragma omp barrier
            checksum+=fma_registers();
            #pragma omp barrier
            #pragma omp master
            elapsed=now()-start;
        }
        if (!(checksum>0)) return 2;
        const double rate=(double)FMA_ITERS*FMA_CHAINS*32*t/elapsed/1e9;
        if (rate>best) best=rate;
    }
    puts("control,tier,threads,working_set_bytes,rate_giga");
    printf("fma,register,%d,0,%.5f\n",t,best);
    for (int s=2;s<=3;++s) {
        measure("L1",t,16u*1024*t,s);
        measure("L2",t,512u*1024*t,s);
        measure("L3",t,(t==8 ? 10u : 6u)<<20,s);
        measure("DRAM",t,256u<<20,s);
    }
    return 0;
}
