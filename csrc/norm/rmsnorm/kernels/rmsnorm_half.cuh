
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>

namespace kernforge {
namespace detail {

constexpr int kRMSNormHalfBlockSize = 256;
constexpr int kRMSNormHalfWarpSize = 32;
constexpr int kRMSNormHalfNumWarps =
    kRMSNormHalfBlockSize / kRMSNormHalfWarpSize;
constexpr int kRMSNormHalfVecWidth = 2;

template <typename T>
struct RMSNormHalfOps;

template <>
struct RMSNormHalfOps<__half> {
    using Pack = __half2;

    __device__ static float2 to_float2(Pack value) {
        return __half22float2(value);
    }

    __device__ static Pack from_float2(float2 value) {
        return __float22half2_rn(value);
    }
};

template <>
struct RMSNormHalfOps<__nv_bfloat16> {
    using Pack = __nv_bfloat162;

    __device__ static float2 to_float2(Pack value) {
        return __bfloat1622float2(value);
    }

    __device__ static Pack from_float2(float2 value) {
        return __float22bfloat162_rn(value);
    }
};

template <typename T>
__global__ void rmsnorm_half_kernel(
        const T* input,
        const T* weight,
        T* output,
        int cols, float eps) {

    using Ops = RMSNormHalfOps<T>;
    using Pack = typename Ops::Pack;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / kRMSNormHalfWarpSize;
    const int lane_id = tid % kRMSNormHalfWarpSize;

    constexpr unsigned int kFullMask = 0xffffffffu;

    __shared__ float warp_sums[kRMSNormHalfNumWarps];

    const size_t row_offset = static_cast<size_t>(row) * cols;
    const Pack* x2 = reinterpret_cast<const Pack*>(input + row_offset);
    const Pack* w2 = reinterpret_cast<const Pack*>(weight);
    Pack* y2 = reinterpret_cast<Pack*>(output + row_offset);

    const int vec_cols = cols / kRMSNormHalfVecWidth;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int i = tid; i < vec_cols; i += blockDim.x) {
        const float2 v = Ops::to_float2(x2[i]);

        acc0 += v.x * v.x;
        acc1 += v.y * v.y;
    }

    float sum = acc0 + acc1;

    #pragma unroll
    for (int offset = kRMSNormHalfWarpSize / 2;
         offset > 0; offset >>= 1) {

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
        float block_sum = lane_id < kRMSNormHalfNumWarps
                        ? warp_sums[lane_id] : 0.0f;

        #pragma unroll
        for (int offset = kRMSNormHalfNumWarps / 2;
             offset > 0; offset >>= 1) {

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

    for (int i = tid; i < vec_cols; i += blockDim.x) {
        const float2 v = Ops::to_float2(x2[i]);
        const float2 w = Ops::to_float2(w2[i]);

        const float2 result = make_float2(
            v.x * inv_rms * w.x,
            v.y * inv_rms * w.y
        );

        y2[i] = Ops::from_float2(result);
    }
}

} // namespace detail
} // namespace kernforge
