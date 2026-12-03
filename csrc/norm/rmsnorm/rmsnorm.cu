#include "kernforge/norm/rmsnorm.h"

#include "rmsnorm_internal.h"
#include "kernels/rmsnorm_naive.cuh"
#include "kernels/rmsnorm_warp.cuh"
#include "kernels/rmsnorm_vectorized.cuh"
#include "kernels/rmsnorm_register_cache.cuh"
#include "kernels/rmsnorm_warp_multirow.cuh"
#include "kernels/rmsnorm_half.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace kernforge {
namespace detail {


cudaError_t launch_rmsnorm (
        const float* input,
        const float* weight,
        float* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream,
        RMSNormImpl impl) {
    
    if (input == nullptr ||
        weight == nullptr ||
        output == nullptr ||
        rows <= 0 ||
        cols <= 0 ||
        !std::isfinite(eps) ||
        eps <= 0.0f) {
        
        return cudaErrorInvalidValue;
    }

    switch (impl) {
        case RMSNormImpl::Naive: {
            constexpr int threads = 256;

            dim3 grid(rows);
            dim3 block(threads);
            rmsnorm_naive_kernel<<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            break;
        }
        case RMSNormImpl::WarpShuffle: {
            constexpr int threads = kRMSNormWarpBlockSize;
            dim3 grid(rows);
            dim3 block(threads);
            rmsnorm_warp_kernel<<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            break;
        }
        case RMSNormImpl::Vectorized: {
            const auto aligned16 = [](const void* ptr) {
                return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
            };

            if (cols % kRMSNormVecWidth != 0 ||
                    !aligned16(input) ||
                    !aligned16(weight) ||
                    !aligned16(output)) {
                return cudaErrorInvalidValue;
            }

            constexpr int threads = kRMSNormVecBlockSize;
            dim3 grid(rows);
            dim3 block(threads);

            rmsnorm_vectorized_kernel<<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            
            break;

        }
        case RMSNormImpl::RegisterCache: {
            const auto aligned16 = [](const void* ptr) {
                return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;};
            
            if (cols % kRMSNormCacheVecWidth != 0 ||
                    !aligned16(input) ||
                    !aligned16(weight) ||
                    !aligned16(output)) {
                return cudaErrorInvalidValue;
            }

            if (cols > kRMSNormCacheMaxCols) {
                rmsnorm_vectorized_kernel
                    <<<rows, kRMSNormVecBlockSize, 0, stream>>>(
                        input, weight, output, cols, eps);
            } else {
                rmsnorm_register_cache_kernel
                    <<<rows, kRMSNormCacheBlockSize, 0, stream>>>(
                        input, weight, output, cols, eps);
            }
            break;
        }
        case RMSNormImpl::WarpMultiRow: {
            const auto aligned16 = [](const void* ptr) {
                return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;};
            if (cols % kRMSNormMultiVecWidth != 0 ||
                    !aligned16(input) ||
                    !aligned16(weight) ||
                    !aligned16(output)) {
                return cudaErrorInvalidValue;
            }

            constexpr int threads = kRMSNormMultiBlockSize;
            const int blocks = (rows - 1) / kRMSNormMultiRowsPerBlock + 1;
            rmsnorm_warp_multirow_kernel
                <<<blocks, threads, 0, stream>>>(
                    input, weight, output, rows, cols, eps);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_rmsnorm_half(
        const T* input,
        const T* weight,
        T* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream) {

    if (input == nullptr ||
        weight == nullptr ||
        output == nullptr ||
        rows <= 0 ||
        cols <= 0 ||
        !std::isfinite(eps) ||
        eps <= 0.0f) {

        return cudaErrorInvalidValue;
    }

    const auto aligned4 = [](const void* ptr) {
        return reinterpret_cast<std::uintptr_t>(ptr) % 4 == 0;
    };

    if (cols % kRMSNormHalfVecWidth != 0 ||
        !aligned4(input) ||
        !aligned4(weight) ||
        !aligned4(output)) {

        return cudaErrorInvalidValue;
    }

    constexpr int threads = kRMSNormHalfBlockSize;

    dim3 grid(rows);
    dim3 block(threads);

    rmsnorm_half_kernel<T><<<grid, block, 0, stream>>>(
        input, weight, output, cols, eps);

    return cudaPeekAtLastError();
}

} // namespace detail

cudaError_t rmsnorm(
        const float* input,
        const float* weight,
        float* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream) {

    return detail::launch_rmsnorm(
        input, weight, output,
        rows, cols, eps, stream,
        detail::RMSNormImpl::WarpMultiRow);
}

cudaError_t rmsnorm(
        const __half* input,
        const __half* weight,
        __half* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream) {

    return detail::launch_rmsnorm_half(
        input, weight, output,
        rows, cols, eps, stream);
}

cudaError_t rmsnorm(
        const __nv_bfloat16* input,
        const __nv_bfloat16* weight,
        __nv_bfloat16* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream) {

    return detail::launch_rmsnorm_half(
        input, weight, output,
        rows, cols, eps, stream);

}
} // namespace kernforge