#pragma once

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace kernforge {

// FP32
cudaError_t rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream = nullptr
);

// FP16
cudaError_t rmsnorm(
    const __half* input,
    const __half* weight,
    __half* output,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream = nullptr);

// BF16
cudaError_t rmsnorm(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    __nv_bfloat16* output,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream = nullptr);

} // namespace kernforge