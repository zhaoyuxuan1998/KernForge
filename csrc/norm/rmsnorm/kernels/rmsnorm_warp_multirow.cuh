#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormMultiWarpSize = 32;
constexpr int kRMSNormMultiBlockSize = 256;
constexpr int kRMSNormMultiVecWidth = 4;
constexpr int kRMSNormMultiRowsPerBlock = 
    kRMSNormMultiBlockSize / kRMSNormMultiWarpSize;

__global__ void rmsnorm_warp_multirow_kernel (
        const float* input,
        const float* weight,
        float* output,
        int rows, int cols, float eps) {
    
    const int tid = threadIdx.x;
    const int warp_id = tid / kRMSNormMultiWarpSize;
    const int lane_id = tid % kRMSNormMultiWarpSize;

    const int row = blockIdx.x * kRMSNormMultiRowsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }
    constexpr unsigned int kFullMask = 0xffffffffu;

    const size_t row_offset = static_cast<size_t>(row) * cols;
    const float4* x4 = reinterpret_cast<const float4*>(input + row_offset);
    const float4* w4 = reinterpret_cast<const float4*>(weight);
    float4* y4 = reinterpret_cast<float4*>(output + row_offset);

    const int vec_cols = cols / kRMSNormMultiVecWidth;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (int i = lane_id; i < vec_cols; i += kRMSNormMultiWarpSize) {
        const float4 v = x4[i];
        acc0 += v.x * v.x;
        acc1 += v.y * v.y;
        acc2 += v.z * v.z;
        acc3 += v.w * v.w;
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);

    #pragma unroll
    for (int offset = kRMSNormMultiWarpSize / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_down_sync(kFullMask, sum, offset);
        if (lane_id < offset) {
            sum += other;
        }
    }

    float inv_rms = 0.0f;
    if (lane_id == 0) {
        inv_rms = rsqrtf(sum / cols + eps);
    }
    inv_rms = __shfl_sync(kFullMask, inv_rms, 0);

    for (int i = lane_id; i < vec_cols; i += kRMSNormMultiWarpSize) {
        const float4 v = x4[i];
        const float4 w = w4[i];

        float4 result;
        result.x = v.x * inv_rms * w.x;
        result.y = v.y * inv_rms * w.y;
        result.z = v.z * inv_rms * w.z;
        result.w = v.w * inv_rms * w.w;

        y4[i] = result;
    }
}

} // namespace detail
} // namespace kernforge