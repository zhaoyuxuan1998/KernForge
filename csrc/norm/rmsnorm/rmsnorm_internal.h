#pragma once

#include <cuda_runtime.h>

namespace kernforge {
namespace detail {

enum class RMSNormImpl {
    Naive,
    WarpShuffle,
    Vectorized,
    RegisterCache,
    WarpMultiRow
};

cudaError_t launch_rmsnorm (
        const float* input,
        const float* weight,
        float* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream,
        RMSNormImpl impl
);
}
}