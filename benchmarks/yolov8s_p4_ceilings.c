#define main chw32_ceiling_legacy_main
#include "chw32_ceiling.c"
#undef main
#include "yolov8s_p4_pmu.h"
#include <string.h>

static __attribute__((noinline)) void load_lines(const float *p, size_t n) {
    for (size_t i = 0; i < n; i += 128)
        __asm__ volatile(
            "vmovaps   0(%0), %%zmm0\n\tvmovaps  64(%0), %%zmm1\n\t"
            "vmovaps 128(%0), %%zmm2\n\tvmovaps 192(%0), %%zmm3\n\t"
            "vmovaps 256(%0), %%zmm4\n\tvmovaps 320(%0), %%zmm5\n\t"
            "vmovaps 384(%0), %%zmm6\n\tvmovaps 448(%0), %%zmm7"
            :: "r"(p + i) : "memory", "zmm0", "zmm1", "zmm2", "zmm3",
             "zmm4", "zmm5", "zmm6", "zmm7");
}

static __attribute__((noinline)) void store_lines(float *p, size_t n) {
    const __m512 v = _mm512_set1_ps(1.0f);
    for (size_t i = 0; i < n; i += 128)
        __asm__ volatile(
            "vmovaps %0,   0(%1)\n\tvmovaps %0,  64(%1)\n\t"
            "vmovaps %0, 128(%1)\n\tvmovaps %0, 192(%1)\n\t"
            "vmovaps %0, 256(%1)\n\tvmovaps %0, 320(%1)\n\t"
            "vmovaps %0, 384(%1)\n\tvmovaps %0, 448(%1)"
            :: "v"(v), "r"(p + i) : "memory");
}

static __attribute__((noinline)) void integer_adds(void) {
    uint64_t a=0,b=0,c=0,d=0;
    for (int i=0; i<1000000; ++i)
        __asm__ volatile(
            "addq $1,%0\n\taddq $1,%1\n\taddq $1,%2\n\taddq $1,%3\n\t"
            "addq $1,%0\n\taddq $1,%1\n\taddq $1,%2\n\taddq $1,%3"
            : "+r"(a), "+r"(b), "+r"(c), "+r"(d) :: "cc");
}

enum kind { FMA, LOAD, STORE, COPY, ADD, INTEGER, BARRIER };
static const char *names[] = {"fma", "load", "store", "copy", "add", "integer", "barrier"};

static void run(enum kind kind, const char *tier, int threads, size_t bytes) {
    const int streams = kind == COPY ? 2 : kind == ADD ? 3 : 1;
    const size_t n = (bytes / (threads * streams * sizeof(float))) & ~(size_t)127;
    const uint64_t actual = n * threads * streams * sizeof(float);
    const int reps = !actual ? (kind == BARRIER ? 1000 : 6) : (128u << 20) / actual + 3;
    const uint64_t work = kind == FMA ? (uint64_t)FMA_ITERS * FMA_CHAINS * 32 * threads * reps
                        : kind == INTEGER ? 8000000ULL * reps * threads
                        : kind == BARRIER ? (uint64_t)reps : actual * reps;
    for (int trial = 0; trial < 15; ++trial) {
        uint64_t start = 0, elapsed = 0, cycles = 0, ref = 0, instructions = 0;
        uint64_t enabled = 0, running = 0;
        int pmu_error = 0;
        #pragma omp parallel num_threads(threads) reduction(+:cycles,ref,instructions,enabled,running) reduction(max:pmu_error)
        {
            float *a = n ? _mm_malloc(n * sizeof(float), 64) : NULL;
            float *d = streams > 1 ? _mm_malloc(n * sizeof(float), 64) : NULL;
            float *b = streams > 2 ? _mm_malloc(n * sizeof(float), 64) : NULL;
            if ((n && !a) || (streams > 1 && !d) || (streams > 2 && !b)) exit(2);
            for (size_t i=0; i<n; ++i) { a[i]=i%11; if (d) d[i]=1; if (b) b[i]=i%31; }
            if (kind == FMA) fma_registers();
            if (kind == LOAD) load_lines(a,n);
            if (kind == STORE) store_lines(a,n);
            if (kind == COPY) copy_stream(d,a,n);
            if (kind == ADD) add_stream(d,a,b,n);
            #pragma omp barrier
            #pragma omp master
            start = p4_clock(CLOCK_MONOTONIC_RAW);
            #pragma omp barrier
            const p4_counts before = p4_read();
            for (int r = 0; r < reps; ++r) {
                switch (kind) {
                    case FMA: {
                        float checksum = fma_registers();
                        __asm__ volatile ("" :: "x"(checksum));
                        break;
                    }
                    case LOAD: load_lines(a,n); break;
                    case STORE: store_lines(a,n); break;
                    case COPY: copy_stream(d,a,n); break;
                    case ADD: add_stream(d,a,b,n); break;
                    case INTEGER: integer_adds(); break;
                    case BARRIER: {
                        #pragma omp barrier
                        break;
                    }
                }
            }
            const p4_counts after = p4_read();
            cycles += after.values[0] - before.values[0];
            ref += after.values[1] - before.values[1];
            instructions += after.values[2] - before.values[2];
            running += after.running - before.running;
            enabled += after.enabled - before.enabled;
            pmu_error = p4_pmu_error();
            #pragma omp barrier
            #pragma omp master
            elapsed = p4_clock(CLOCK_MONOTONIC_RAW) - start;
            _mm_free(a); _mm_free(d); _mm_free(b);
        }
        printf("%s,%s,%d,%d,%zu,%d,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%d\n",
               names[kind],tier,threads,trial,actual,reps,(unsigned long long)work,
               (unsigned long long)elapsed,(unsigned long long)cycles,(unsigned long long)ref,
               (unsigned long long)instructions,(unsigned long long)enabled,
               (unsigned long long)running,pmu_error);
        fflush(stdout);
    }
}

int main(int argc, char **argv) {
    const int t = argc == 2 ? atoi(argv[1]) : 0;
    if (t != 1 && t != 2 && t != 4 && t != 8) return 2;
    if (setenv("Y8_PMU_SET", "basic", 1)) return 2;
    puts("kind,tier,threads,trial,working_set_bytes,repeats,work,elapsed_ns,cycles,ref_cycles,instructions,pmu_enabled_ns,pmu_running_ns,pmu_error");
    run(FMA,"register",t,0);
    run(INTEGER,"register",t,0);
    run(LOAD,"L1",t,16u*1024*t);
    run(STORE,"L1",t,16u*1024*t);
    for (int kind=COPY; kind<=ADD; ++kind) {
        run(kind,"L1",t,16u*1024*t);
        run(kind,"L2",t,512u*1024*t);
        run(kind,"L3",t,(t==8 ? 10u : 6u)<<20);
        run(kind,"DRAM",t,192u<<20);
    }
    run(BARRIER,"team",t,0);
    for (int trial = 0; trial < 15; ++trial) {
        const int reps = 1000;
        const uint64_t start = p4_clock(CLOCK_MONOTONIC_RAW);
        for (int i=0; i<reps; ++i) {
            #pragma omp parallel num_threads(t)
            __asm__ volatile("" ::: "memory");
        }
        printf("fork_join,team,%d,%d,0,%d,%d,%llu,,,,,,\n",
               t,trial,reps,reps,(unsigned long long)(p4_clock(CLOCK_MONOTONIC_RAW)-start));
    }
    return 0;
}
