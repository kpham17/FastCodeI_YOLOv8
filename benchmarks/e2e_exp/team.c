#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

int e2e_team(int *cpus, int *tids, int capacity)
{
    int threads = 0;
    #pragma omp parallel
    {
        const int rank = omp_get_thread_num();
        #pragma omp master
        threads = omp_get_num_threads();
        if (rank < capacity) {
            cpus[rank] = sched_getcpu();
            tids[rank] = (int)syscall(SYS_gettid);
        }
    }
    return threads;
}
