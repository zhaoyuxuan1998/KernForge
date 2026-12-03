#pragma once

#include "kernforge/norm/rmsnorm.h"

namespace kernforge {
namespace detail {

enum class RMSNormImpl {
    Naive,
    WarpShuffle,
    Vectorized,
    RegisterCache,
    WarpMultiRow
};

template <typename T>
cudaError_t launch_rmsnorm(
    const T* input,
    const T* weight,
    T* output,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream,
    RMSNormImpl impl);

} // namespace detail
} // namespace kernforge
