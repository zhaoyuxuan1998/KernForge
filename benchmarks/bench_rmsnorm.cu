#include "rmsnorm_internal.h"

#include <array>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <random>
#include <vector>

namespace {

using kernforge::detail::RMSNormImpl;

constexpr int kWarmupIterations = 20;
constexpr int kTimedIterations = 200;
constexpr float kEps = 1e-6f;

struct Shape {
    int rows;
    int cols;
};

constexpr Shape kShapes[] = {{1, 1024}, {256, 1024}, {256, 4096}};

template <typename T, RMSNormImpl Impl>
cudaError_t launch_variant(const T* input, const T* weight, T* output,
                           int rows, int cols, float eps, cudaStream_t stream) {
    return kernforge::detail::launch_rmsnorm(input, weight, output, rows, cols, eps, stream, Impl);
}

template <typename T>
struct Implementation {
    const char* name;
    cudaError_t (*launch)(const T*, const T*, T*, int, int, float, cudaStream_t);
};

template <typename T>
constexpr Implementation<T> kImplementations[] = {
    {"Naive", launch_variant<T, RMSNormImpl::Naive>},
    {"WarpShuffle", launch_variant<T, RMSNormImpl::WarpShuffle>},
    {"Vectorized", launch_variant<T, RMSNormImpl::Vectorized>},
    {"RegisterCache", launch_variant<T, RMSNormImpl::RegisterCache>},
    {"WarpMultiRow", launch_variant<T, RMSNormImpl::WarpMultiRow>},
    {"CachedBlock", launch_variant<T, RMSNormImpl::CachedBlock>},
};

using Timings = std::array<double, std::size(kImplementations<float>)>;

template <typename T>
struct BenchmarkResources {
    T* input = nullptr;
    T* weight = nullptr;
    T* output = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    ~BenchmarkResources() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (stream) cudaStreamDestroy(stream);
        if (input) cudaFree(input);
        if (weight) cudaFree(weight);
        if (output) cudaFree(output);
    }
};

bool check_cuda(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

template <typename T>
bool measure(const BenchmarkResources<T>& gpu, Shape shape,
             const Implementation<T>& implementation, double& average_us) {
    const auto launch = [&]() {
        return check_cuda(implementation.launch(
            gpu.input, gpu.weight, gpu.output, shape.rows, shape.cols,
            kEps, gpu.stream), implementation.name);
    };

    for (int i = 0; i < kWarmupIterations; ++i) {
        if (!launch()) return false;
    }
    if (!check_cuda(cudaEventRecord(gpu.start, gpu.stream), "cudaEventRecord(start)")) {
        return false;
    }

    for (int i = 0; i < kTimedIterations; ++i) {
        if (!launch()) return false;
    }
    if (!check_cuda(cudaEventRecord(gpu.stop, gpu.stream), "cudaEventRecord(stop)") ||
        !check_cuda(cudaEventSynchronize(gpu.stop), "cudaEventSynchronize(stop)")) {
        return false;
    }

    float elapsed_ms = 0.0f;
    if (!check_cuda(cudaEventElapsedTime(&elapsed_ms, gpu.start, gpu.stop),
                    "cudaEventElapsedTime")) {
        return false;
    }
    average_us = static_cast<double>(elapsed_ms) * 1000.0 / kTimedIterations;
    return true;
}

template <typename T>
bool measure_type(Shape shape, const std::vector<float>& input, const std::vector<float>& weight,
                  Timings& timings) {
    std::vector<T> typed_input(input.size());
    std::vector<T> typed_weight(weight.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        typed_input[i] = kernforge::detail::rmsnorm_from_float<T>(input[i]);
    }
    for (std::size_t i = 0; i < weight.size(); ++i) {
        typed_weight[i] = kernforge::detail::rmsnorm_from_float<T>(weight[i]);
    }

    const auto input_bytes = typed_input.size() * sizeof(T);
    const auto weight_bytes = typed_weight.size() * sizeof(T);
    BenchmarkResources<T> gpu;
    if (!check_cuda(cudaMalloc(&gpu.input, input_bytes), "cudaMalloc(input)") ||
        !check_cuda(cudaMalloc(&gpu.weight, weight_bytes), "cudaMalloc(weight)") ||
        !check_cuda(cudaMalloc(&gpu.output, input_bytes), "cudaMalloc(output)") ||
        !check_cuda(cudaStreamCreateWithFlags(&gpu.stream, cudaStreamNonBlocking),
                    "cudaStreamCreateWithFlags") ||
        !check_cuda(cudaEventCreate(&gpu.start), "cudaEventCreate(start)") ||
        !check_cuda(cudaEventCreate(&gpu.stop), "cudaEventCreate(stop)")) {
        return false;
    }
    if (!check_cuda(cudaMemcpyAsync(gpu.input, typed_input.data(), input_bytes,
                                   cudaMemcpyHostToDevice, gpu.stream), "cudaMemcpyAsync(input)") ||
        !check_cuda(cudaMemcpyAsync(gpu.weight, typed_weight.data(), weight_bytes,
                                   cudaMemcpyHostToDevice, gpu.stream), "cudaMemcpyAsync(weight)")) {
        return false;
    }

    for (std::size_t i = 0; i < timings.size(); ++i) {
        if (!measure(gpu, shape, kImplementations<T>[i], timings[i])) return false;
    }
    return true;
}

bool run_shape(Shape shape, std::mt19937& rng) {
    const auto elements = static_cast<std::size_t>(shape.rows) * shape.cols;
    std::vector<float> input(elements);
    std::vector<float> weight(shape.cols);
    std::uniform_real_distribution<float> value(-1.0f, 1.0f);
    for (float& x : input) x = value(rng);
    for (float& w : weight) w = value(rng);

    Timings fp32{}, fp16{}, bf16{};
    if (!measure_type<float>(shape, input, weight, fp32) ||
        !measure_type<__half>(shape, input, weight, fp16) ||
        !measure_type<__nv_bfloat16>(shape, input, weight, bf16)) {
        return false;
    }

    std::cout << '\n' << '[' << shape.rows << ", " << shape.cols << "]\n"
              << std::left << std::setw(16) << "Implementation"
              << std::right << std::setw(12) << "FP32 (us)"
              << std::setw(12) << "FP16 (us)"
              << std::setw(12) << "BF16 (us)"
              << std::setw(15) << "vs Naive*"
              << std::setw(14) << "FP16 speedup*"
              << std::setw(14) << "BF16 speedup*" << '\n';

    for (std::size_t i = 0; i < fp32.size(); ++i) {
        std::cout << std::left << std::setw(16) << kImplementations<float>[i].name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(12) << fp32[i]
                  << std::setw(12) << fp16[i]
                  << std::setw(12) << bf16[i]
                  << std::setw(14) << fp32.front() / fp32[i] << 'x'
                  << std::setw(13) << fp32[i] / fp16[i] << 'x'
                  << std::setw(13) << fp32[i] / bf16[i] << "x\n";
    }
    return true;
}

} // namespace

int main() {
    std::cout << "RMSNorm benchmark (" << kWarmupIterations << " warm-up, "
              << kTimedIterations << " timed launches per implementation and dtype)\n"
              << "* Speedup vs FP32 Naive, then vs the same implementation in FP32.\n";
    std::mt19937 rng(1234);
    for (const auto& shape : kShapes) {
        if (!run_shape(shape, rng)) return 1;
    }
    return 0;
}
