#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace kernforge {

// T may be float, __half, or __nv_bfloat16.
// Input and output are contiguous row-major [rows, cols]. Weight has cols elements.
// cols must be a multiple of 16 / sizeof(T), and all pointers must be 16-byte aligned.
// Each row's sum of squares must fit in FP32.
template <typename T>
cudaError_t rmsnorm(
    const T* input,
    const T* weight,
    T* output,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream = nullptr);

namespace detail {

template <typename T>
__host__ __device__ float rmsnorm_to_float(T value) {
    return static_cast<float>(value);
}

template <typename T>
__host__ __device__ T rmsnorm_from_float(float value) {
    return static_cast<T>(value);
}

// A 16-byte pack holds four FP32 or eight FP16/BF16 values.
template <typename T>
struct alignas(16) RMSNormPack {
    static constexpr int width = 16 / sizeof(T);
    T values[width];
};

#if defined(__CUDACC__)
template <typename T>
__device__ RMSNormPack<T> scale_rmsnorm_pack(
        const RMSNormPack<T>& input, const RMSNormPack<T>& weight, float inv_rms) {
    RMSNormPack<T> result;
    #pragma unroll
    for (int j = 0; j < RMSNormPack<T>::width; ++j) {
        result.values[j] = rmsnorm_from_float<T>(
            rmsnorm_to_float(input.values[j]) * inv_rms * rmsnorm_to_float(weight.values[j]));
    }
    return result;
}
#endif

} // namespace detail
} // namespace kernforge
