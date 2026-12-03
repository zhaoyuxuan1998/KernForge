#pragma once

#include "kernforge/norm/rmsnorm.h"

#include <cuda_runtime.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormMultiWarpSize = 32;
constexpr int kRMSNormMultiBlockSize = 256;
constexpr int kRMSNormMultiRowsPerBlock = 
    kRMSNormMultiBlockSize / kRMSNormMultiWarpSize;

template <typename T>
__global__ void rmsnorm_warp_multirow_kernel (
        const T* input,
        const T* weight,
        T* output,
        int rows, int cols, float eps) {
    
    const int tid = threadIdx.x;
    const int warp_id = tid / kRMSNormMultiWarpSize;
    const int lane_id = tid % kRMSNormMultiWarpSize;

    const int row = blockIdx.x * kRMSNormMultiRowsPerBlock + warp_id;
    if (row >= rows) {
        return;
    }
    constexpr unsigned int kFullMask = 0xffffffffu;

    using Pack = RMSNormPack<T>;
    const size_t row_offset = static_cast<size_t>(row) * cols;
    const Pack* x_packs = reinterpret_cast<const Pack*>(input + row_offset);
    const Pack* w_packs = reinterpret_cast<const Pack*>(weight);
    Pack* y_packs = reinterpret_cast<Pack*>(output + row_offset);

    const int vec_cols = cols / Pack::width;

    float accumulators[Pack::width] = {};
    for (int i = lane_id; i < vec_cols; i += kRMSNormMultiWarpSize) {
        const Pack v = x_packs[i];
        #pragma unroll
        for (int j = 0; j < Pack::width; ++j) {
            const float value = rmsnorm_to_float(v.values[j]);
            accumulators[j] += value * value;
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
        const Pack v = x_packs[i];
        const Pack w = w_packs[i];

        y_packs[i] = scale_rmsnorm_pack(v, w, inv_rms);
    }
}

} // namespace detail
} // namespace kernforge
