#pragma once

#include "kernforge/norm/rmsnorm.h"

#include <cuda_runtime.h>

#include <cub/block/block_reduce.cuh>
#include <cstddef>

namespace kernforge::detail {

constexpr int kRMSNormCachedBlockSize = 128;

template <typename T>
__global__ void rmsnorm_cached_block_kernel(
        const T* input, const T* weight, T* output, int cols, float eps) {
    using Pack = RMSNormPack<T>;
    using BlockReduce = cub::BlockReduce<float, kRMSNormCachedBlockSize>;
    constexpr int kCacheSlots = 4;
    constexpr int kCachedPacks = kCacheSlots * kRMSNormCachedBlockSize;

    const auto row_offset = static_cast<std::size_t>(blockIdx.x) * cols;
    const auto* x = reinterpret_cast<const Pack*>(input + row_offset);
    const auto* w = reinterpret_cast<const Pack*>(weight);
    auto* y = reinterpret_cast<Pack*>(output + row_offset);
    const int pack_count = cols / Pack::width;
    const int tid = threadIdx.x;

    __shared__ typename BlockReduce::TempStorage reduction;
    __shared__ float inv_rms;
    Pack cache[kCacheSlots];
    float sums[Pack::width] = {};

    const auto accumulate = [&](const Pack& pack) {
        #pragma unroll
        for (int j = 0; j < Pack::width; ++j) {
            const float value = rmsnorm_to_float(pack.values[j]);
            sums[j] += value * value;
        }
    };

    // Keep the first tile in registers and stream any remaining packs.
    #pragma unroll
    for (int slot = 0; slot < kCacheSlots; ++slot) {
        const int i = tid + slot * kRMSNormCachedBlockSize;
        if (i < pack_count) {
            cache[slot] = x[i];
            accumulate(cache[slot]);
        }
    }
    for (int i = tid + kCachedPacks; i < pack_count; i += kRMSNormCachedBlockSize) {
        accumulate(x[i]);
    }

    float thread_sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < Pack::width; ++j) {
        thread_sum += sums[j];
    }
    const float row_sum = BlockReduce(reduction).Sum(thread_sum);
    if (tid == 0) {
        inv_rms = rsqrtf(row_sum / cols + eps);
    }
    __syncthreads();
    const float scale = inv_rms;

    #pragma unroll
    for (int slot = 0; slot < kCacheSlots; ++slot) {
        const int i = tid + slot * kRMSNormCachedBlockSize;
        if (i < pack_count) {
            y[i] = scale_rmsnorm_pack(cache[slot], w[i], scale);
        }
    }
    for (int i = tid + kCachedPacks; i < pack_count; i += kRMSNormCachedBlockSize) {
        y[i] = scale_rmsnorm_pack(x[i], w[i], scale);
    }
}

} // namespace kernforge::detail
