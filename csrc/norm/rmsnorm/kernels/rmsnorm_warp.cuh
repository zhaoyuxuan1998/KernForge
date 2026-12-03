#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormWarpSize = 32;
constexpr int kRMSNormWarpBlockSize = 256;
constexpr int kRMSNormWarpNumWarps = 
    kRMSNormWarpBlockSize / kRMSNormWarpSize;
constexpr unsigned int kRMSNormFullMask = 0xffffffffu;

__global__ void rmsnorm_warp_kernel(
        const float* input,
        const float* weight,
        float* output,
        int cols,
        float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const int warp_id = tid / kRMSNormWarpSize;
    const int lane_id = tid % kRMSNormWarpSize;

    __shared__ float warp_sums[kRMSNormWarpNumWarps];

    const float* x = input + static_cast<size_t>(row) * cols;
    float* y = output + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    for (int i = tid; i < cols; i += blockDim.x) {
        const float v = x[i];
        sum += v * v;
    }

    #pragma unroll
    for (int offset = kRMSNormWarpSize / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(kRMSNormFullMask, sum, offset);
        if (lane_id < offset) {
            sum += other;
        }
    }

    if (lane_id == 0) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = 0.0f;
        if (lane_id < kRMSNormWarpNumWarps) {
            block_sum = warp_sums[lane_id];
        }

        #pragma unroll
        for (int offset = kRMSNormWarpNumWarps / 2; offset > 0; offset >>= 1) {
            const float other = __shfl_down_sync(kRMSNormFullMask, block_sum, offset);
            if (lane_id < offset) {
                block_sum += other;
            }
        }
        if (lane_id == 0) {
            warp_sums[0] = block_sum;
        }
    }
    __syncthreads();

    const float inv_rms = rsqrtf(warp_sums[0] / cols + eps);

    for (int i = tid; i < cols; i += blockDim.x) {
        y[i] = x[i] * inv_rms * weight[i];
    }
}

} // namespace detail
} // namespace kernforge