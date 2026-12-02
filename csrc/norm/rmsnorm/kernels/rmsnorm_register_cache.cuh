#pragma once

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormCacheBlockSize = 256;
constexpr int kRMSNormCacheWarpSize = 32;
constexpr int kRMSNormCacheVecWidth = 4;
constexpr int kRMSNormCacheNumWarps = 
    kRMSNormCacheBlockSize / kRMSNormCacheWarpSize;
constexpr int kRMSNormCacheSlots = 4;
constexpr int kRMSNormCacheMaxCols = 
    kRMSNormCacheBlockSize *
    kRMSNormCacheVecWidth *
    kRMSNormCacheSlots;

__global__ void rmsnorm_register_cache_kernel(
        const float* input,
        const float* weight,
        float* output,
        int cols, float eps) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_id = tid % kRMSNormCacheWarpSize;
    const int warp_id = tid / kRMSNormCacheWarpSize;

    constexpr unsigned int kFullMask = 0xffffffffu;

    __shared__ float warp_sums[kRMSNormCacheNumWarps];

    const size_t row_offset = static_cast<size_t>(row) * cols;
    const float4* x4 = reinterpret_cast<const float4*>(input + row_offset);
    const float4* w4 = reinterpret_cast<const float4*>(weight);

    float4* y4 = reinterpret_cast<float4*>(output + row_offset);

    const int vec_cols = cols / kRMSNormCacheVecWidth;

    float4 cache[kRMSNormCacheSlots];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    #pragma unroll
    for (int k = 0; k < kRMSNormCacheSlots; k++) {
        const int idx = tid + k * blockDim.x;

        if (idx < vec_cols) {
            const float4 v = x4[idx];
            cache[k] = v;

            acc0 += v.x * v.x;
            acc1 += v.y * v.y;
            acc2 += v.z * v.z;
            acc3 += v.w * v.w;
        }
    }

    float sum = (acc0 + acc1) + (acc2 + acc3);

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = 
            __shfl_down_sync(kFullMask, sum, offset);
        
        if (lane_id < offset) {
            sum += other;
        }
    }

    if (lane_id == 0) {
        warp_sums[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = lane_id < kRMSNormCacheNumWarps
                        ? warp_sums[lane_id] : 0.0f;
        
        #pragma unroll
        for (int offset = kRMSNormCacheNumWarps / 2; offset > 0; offset >>= 1) {
            const float other = 
                __shfl_down_sync(kFullMask, block_sum, offset);
            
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

    #pragma unroll
    for (int k = 0; k < kRMSNormCacheSlots; k++) {
        const int idx = tid + k * blockDim.x;

        if (idx < vec_cols) {
            const float4 v = cache[k];
            const float4 w = w4[idx];

            float4 result;
            result.x = v.x * inv_rms * w.x;
            result.y = v.y * inv_rms * w.y;
            result.z = v.z * inv_rms * w.z;
            result.w = v.w * inv_rms * w.w;

            y4[idx] = result;
        }
    }
}

} // namespace detail
} // namespace kernforge