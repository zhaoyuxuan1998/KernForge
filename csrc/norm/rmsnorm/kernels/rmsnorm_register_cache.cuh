#pragma once

#include "kernforge/norm/rmsnorm.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormCacheBlockSize = 256;
constexpr int kRMSNormCacheWarpSize = 32;
constexpr int kRMSNormCacheNumWarps = 
    kRMSNormCacheBlockSize / kRMSNormCacheWarpSize;
constexpr int kRMSNormCacheSlots = 4;
template <typename T>
constexpr int kRMSNormCacheMaxCols =
    kRMSNormCacheBlockSize * RMSNormPack<T>::width * kRMSNormCacheSlots;

template <typename T>
__global__ void rmsnorm_register_cache_kernel(
        const T* input,
        const T* weight,
        T* output,
        int cols, float eps) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane_id = tid % kRMSNormCacheWarpSize;
    const int warp_id = tid / kRMSNormCacheWarpSize;

    constexpr unsigned int kFullMask = 0xffffffffu;

    __shared__ float warp_sums[kRMSNormCacheNumWarps];

    using Pack = RMSNormPack<T>;
    const size_t row_offset = static_cast<size_t>(row) * cols;
    const Pack* x_packs = reinterpret_cast<const Pack*>(input + row_offset);
    const Pack* w_packs = reinterpret_cast<const Pack*>(weight);

    Pack* y_packs = reinterpret_cast<Pack*>(output + row_offset);

    const int vec_cols = cols / Pack::width;

    Pack cache[kRMSNormCacheSlots];

    float accumulators[Pack::width] = {};
    #pragma unroll
    for (int k = 0; k < kRMSNormCacheSlots; k++) {
        const int idx = tid + k * blockDim.x;

        if (idx < vec_cols) {
            const Pack v = x_packs[idx];
            cache[k] = v;

            #pragma unroll
            for (int j = 0; j < Pack::width; ++j) {
                const float value = rmsnorm_to_float(v.values[j]);
                accumulators[j] += value * value;
            }
        }
    }

    // Pairwise reduction preserves the original float4 grouping.
    #pragma unroll
    for (int stride = 1; stride < Pack::width; stride *= 2) {
        #pragma unroll
        for (int j = 0; j < Pack::width; j += 2 * stride) {
            accumulators[j] += accumulators[j + stride];
        }
    }
    float sum = accumulators[0];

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
            warp_sums[0] = rsqrtf(block_sum / cols + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];

    #pragma unroll
    for (int k = 0; k < kRMSNormCacheSlots; k++) {
        const int idx = tid + k * blockDim.x;

        if (idx < vec_cols) {
            const Pack v = cache[k];
            const Pack w = w_packs[idx];

            y_packs[idx] = scale_rmsnorm_pack(v, w, inv_rms);
        }
    }
}

} // namespace detail
} // namespace kernforge
