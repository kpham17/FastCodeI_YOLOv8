#include "maxpool.h"
#include "yolov8s_blocks.h"

#if FASTCODE_ACTIVATION_BLOCK == 32 && defined(_OPENMP) && !defined(YOLOV8S_SERIAL_POOL)
#include <omp.h>
#endif

int yolov8s_sppf_pool(const float *input, float *output, int side, int channels)
{
#if FASTCODE_ACTIVATION_BLOCK == 32 && defined(_OPENMP) && !defined(YOLOV8S_SERIAL_POOL)
    const int blocks = channels / FASTCODE_ACTIVATION_BLOCK;
    const int limit = omp_get_max_threads();
    const int workers = blocks < limit ? blocks : limit;
    if (side >= 20 && workers > 1 && !omp_in_parallel()) {
        const size_t slice = (size_t)side * side * FASTCODE_ACTIVATION_BLOCK;
        int status = MEMORY_OK;
        #pragma omp parallel for schedule(static) num_threads(workers) reduction(|: status)
        for (int block = 0; block < blocks; ++block) {
            const size_t offset = (size_t)block * slice;
            status |= fast_maxpool2d(input + offset, output + offset, 1, side, side,
                                     FASTCODE_ACTIVATION_BLOCK, 5, 5, 1, 1, 2, 2);
        }
        return status;
    }
#endif
    return fast_maxpool2d(input, output, 1, side, side, channels, 5, 5, 1, 1, 2, 2);
}
