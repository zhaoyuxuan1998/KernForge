#pragma once

#include "kernforge/norm/rmsnorm.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormNaiveBlockSize = 256;
static_assert(kRMSNormNaiveBlockSize > 0 &&
              (kRMSNormNaiveBlockSize & (kRMSNormNaiveBlockSize - 1)) == 0,
              "RMSNorm Naive reduction requires a power-of-two block size");

// 每个 Block 处理一行。
template <typename T>
__global__ void rmsnorm_naive_kernel(
        const T* input,
        const T* weight,
        T* output,
        int cols,
        float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    __shared__ float smem[kRMSNormNaiveBlockSize];

    const T* x = input + static_cast<size_t>(row) * cols;
    T* y = output + static_cast<size_t>(row) * cols;

    float sum = 0.0f;

    for (int i = tid; i < cols; i += blockDim.x) {
        float v = rmsnorm_to_float(x[i]);
        sum += v * v;
    }

    smem[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }

    float inv_rms = rsqrtf(smem[0] / cols + eps);

    for (int i = tid; i < cols; i += blockDim.x) {
        y[i] = rmsnorm_from_float<T>(
            rmsnorm_to_float(x[i]) * inv_rms * rmsnorm_to_float(weight[i]));
    }
}

} // namespace detail
} // namespace kernforge
