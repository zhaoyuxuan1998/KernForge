#include "rmsnorm_internal.h"
#include "kernels/rmsnorm_naive.cuh"
#include "kernels/rmsnorm_warp_shuffle.cuh"
#include "kernels/rmsnorm_vectorized.cuh"
#include "kernels/rmsnorm_register_cache.cuh"
#include "kernels/rmsnorm_warp_multirow.cuh"
#include "kernels/rmsnorm_cached_block.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace kernforge {
namespace detail {

namespace {

bool valid_rmsnorm_arguments(const void* input, const void* weight,
                             const void* output, int rows, int cols, float eps) {
    return input != nullptr &&
           weight != nullptr &&
           output != nullptr &&
           rows > 0 &&
           cols > 0 &&
           std::isfinite(eps) &&
           eps > 0.0f;
}

template <typename T>
bool valid_vectorized_arguments(const T* input, const T* weight, const T* output, int cols) {
    const auto is_aligned = [](const T* ptr) {
        return reinterpret_cast<std::uintptr_t>(ptr) % alignof(RMSNormPack<T>) == 0;
    };
    return cols % RMSNormPack<T>::width == 0 &&
           is_aligned(input) && is_aligned(weight) && is_aligned(output);
}

} // namespace

template <typename T>
cudaError_t launch_rmsnorm(
        const T* input,
        const T* weight,
        T* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream,
        RMSNormImpl impl) {
    if (!valid_rmsnorm_arguments(input, weight, output, rows, cols, eps)) {
        return cudaErrorInvalidValue;
    }

    switch (impl) {
        case RMSNormImpl::Naive: {
            dim3 grid(rows);
            dim3 block(kRMSNormNaiveBlockSize);
            rmsnorm_naive_kernel<T><<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            break;
        }
        case RMSNormImpl::WarpShuffle: {
            constexpr int threads = kRMSNormWarpBlockSize;
            dim3 grid(rows);
            dim3 block(threads);
            rmsnorm_warp_shuffle_kernel<T><<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            break;
        }
        case RMSNormImpl::Vectorized: {
            if (!valid_vectorized_arguments(input, weight, output, cols)) {
                return cudaErrorInvalidValue;
            }

            constexpr int threads = kRMSNormVecBlockSize;
            dim3 grid(rows);
            dim3 block(threads);

            rmsnorm_vectorized_kernel<T><<<grid, block, 0, stream>>>(
                input, weight, output, cols, eps);
            break;
        }
        case RMSNormImpl::RegisterCache: {
            if (!valid_vectorized_arguments(input, weight, output, cols)) {
                return cudaErrorInvalidValue;
            }

            if (cols > kRMSNormCacheMaxCols<T>) {
                rmsnorm_vectorized_kernel<T>
                    <<<rows, kRMSNormVecBlockSize, 0, stream>>>(
                        input, weight, output, cols, eps);
            } else {
                rmsnorm_register_cache_kernel<T>
                    <<<rows, kRMSNormCacheBlockSize, 0, stream>>>(
                        input, weight, output, cols, eps);
            }
            break;
        }
        case RMSNormImpl::WarpMultiRow: {
            if (!valid_vectorized_arguments(input, weight, output, cols)) {
                return cudaErrorInvalidValue;
            }

            constexpr int threads = kRMSNormMultiBlockSize;
            const int blocks = (rows - 1) / kRMSNormMultiRowsPerBlock + 1;
            rmsnorm_warp_multirow_kernel<T>
                <<<blocks, threads, 0, stream>>>(
                    input, weight, output, rows, cols, eps);
            break;
        }
        case RMSNormImpl::CachedBlock: {
            if (!valid_vectorized_arguments(input, weight, output, cols)) {
                return cudaErrorInvalidValue;
            }

            rmsnorm_cached_block_kernel<T>
                <<<rows, kRMSNormCachedBlockSize, 0, stream>>>(
                    input, weight, output, cols, eps);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaPeekAtLastError();
}

template cudaError_t launch_rmsnorm<float>(
    const float*, const float*, float*, int, int, float, cudaStream_t, RMSNormImpl);
template cudaError_t launch_rmsnorm<__half>(
    const __half*, const __half*, __half*, int, int, float, cudaStream_t, RMSNormImpl);
template cudaError_t launch_rmsnorm<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t, RMSNormImpl);

} // namespace detail

template <typename T>
cudaError_t rmsnorm(
        const T* input,
        const T* weight,
        T* output,
        int rows,
        int cols,
        float eps,
        cudaStream_t stream) {
    return detail::launch_rmsnorm(
        input, weight, output, rows, cols, eps, stream, detail::RMSNormImpl::WarpMultiRow);
}

template cudaError_t rmsnorm<float>(
    const float*, const float*, float*, int, int, float, cudaStream_t);
template cudaError_t rmsnorm<__half>(
    const __half*, const __half*, __half*, int, int, float, cudaStream_t);
template cudaError_t rmsnorm<__nv_bfloat16>(
    const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, float, cudaStream_t);

} // namespace kernforge
