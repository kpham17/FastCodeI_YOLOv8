#define _POSIX_C_SOURCE 200809L
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define INIT(reg) "vxorps %%zmm" #reg ", %%zmm" #reg ", %%zmm" #reg "\n\t"
#define FMA(reg) "vfmadd231ps %%zmm31, %%zmm30, %%zmm" #reg "\n\t"

__attribute__((noinline)) static void fma_loop(unsigned long repetitions)
{
    const uint32_t one = UINT32_C(0x3f800000);
    __asm__ volatile(
        "vpbroadcastd %k[one], %%zmm30\n\t"
        "vpbroadcastd %k[one], %%zmm31\n\t"
        INIT(0) INIT(1) INIT(2) INIT(3) INIT(4) INIT(5)
        INIT(6) INIT(7) INIT(8) INIT(9) INIT(10) INIT(11)
        "1:\n\t"
        ".rept 32\n\t"
        FMA(0) FMA(1) FMA(2) FMA(3) FMA(4) FMA(5)
        FMA(6) FMA(7) FMA(8) FMA(9) FMA(10) FMA(11)
        ".endr\n\t"
        "dec %[repetitions]\n\t"
        "jnz 1b\n\t"
        : [repetitions] "+r" (repetitions)
        : [one] "r" (one)
        : "cc", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5",
          "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm30", "zmm31");
}

static uint64_t now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
}

int main(int argc, char **argv)
{
    if (argc != 2)
        return 2;
    const unsigned long repetitions = strtoul(argv[1], NULL, 10);
    if (repetitions) {
        int threads = 0;
        const uint64_t start = now();
    #pragma omp parallel
        {
        #pragma omp master
            threads = omp_get_num_threads();
            fma_loop(repetitions);
        }
        const uint64_t end = now();
        printf("threads=%d flops=%llu wall_ns=%llu\n", threads,
               (unsigned long long)threads * repetitions * 12 * 32 * 32,
               (unsigned long long)(end - start));

        return 0;
    }

    const unsigned regions = 4096;
    const uint64_t fork_start = now();
    for (unsigned i = 0; i < regions; ++i) {
    #pragma omp parallel
        __asm__ volatile("" ::: "memory");
    }
    printf("empty_regions=%u empty_region_ns=%.3f\n", regions,
           (double)(now() - fork_start) / regions);
    return 0;
}
