
#include "rmsnorm_internal.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

using kernforge::detail::RMSNormImpl;
using kernforge::detail::rmsnorm_from_float;
using kernforge::detail::rmsnorm_to_float;

// CUDA 错误检查
bool check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::cerr << "[CUDA ERROR] "
                  << operation << ": "
                  << cudaGetErrorString(status)
                  << std::endl;
        return false;
    }
    return true;
}

struct TestCase {
    int rows;
    int cols;
    const char* name = "random";
    float eps = 1e-6f;
    float input_scale = 1.0f;
    bool capture_stream = false;
};

bool has_kernel_node(cudaGraph_t graph) {
    size_t count = 0;
    if (!check_cuda(cudaGraphGetNodes(graph, nullptr, &count), "cudaGraphGetNodes(count)")) {
        return false;
    }

    if (count > 0) {
        std::vector<cudaGraphNode_t> nodes(count);
        if (!check_cuda(cudaGraphGetNodes(graph, nodes.data(), &count), "cudaGraphGetNodes")) {
            return false;
        }
        for (cudaGraphNode_t node : nodes) {
            cudaGraphNodeType type;
            if (!check_cuda(cudaGraphNodeGetType(node, &type), "cudaGraphNodeGetType")) {
                return false;
            }
            if (type == cudaGraphNodeTypeKernel) return true;
        }
    }

    std::cerr << "RMSNorm did not enqueue a kernel on the supplied stream\n";
    return false;
}

template <typename T>
bool run_invalid_arguments_test() {
    // Invalid arguments must be rejected on the host before enqueuing a kernel.
    alignas(16) T input[16], weight[16], output[16];

    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    constexpr float eps = 1e-6f;
    const struct {
        const char* name;
        const T* input;
        const T* weight;
        T* output;
        int rows;
        int cols;
        float eps;
    } cases[] = {
        {"null input", nullptr, weight, output, 1, 8, eps},
        {"null weight", input, nullptr, output, 1, 8, eps},
        {"null output", input, weight, nullptr, 1, 8, eps},
        {"zero rows", input, weight, output, 0, 8, eps},
        {"negative rows", input, weight, output, -1, 8, eps},
        {"zero cols", input, weight, output, 1, 0, eps},
        {"negative cols", input, weight, output, 1, -1, eps},
        {"zero eps", input, weight, output, 1, 8, 0.0f},
        {"negative eps", input, weight, output, 1, 8, -eps},
        {"NaN eps", input, weight, output, 1, 8, nan},
        {"infinite eps", input, weight, output, 1, 8, inf},
        {"unsupported vector width", input, weight, output, 1, 3, eps},
        {"unaligned input", input + 1, weight, output, 1, 8, eps},
    };

    bool passed = true;
    for (const auto& test : cases) {
        const cudaError_t status = kernforge::rmsnorm(
            test.input, test.weight, test.output, test.rows, test.cols, test.eps);
        if (status != cudaErrorInvalidValue) {
            std::cerr << "Invalid argument (" << test.name << "): expected cudaErrorInvalidValue, got "
                      << cudaGetErrorName(status) << '\n';
            passed = false;
        }
    }
    return passed;
}

// 执行一组 RMSNorm 正确性测试
template <typename T, typename Launch>
bool run_rmsnorm_test(const TestCase& test, std::mt19937& rng,
                      const char* dtype, const char* implementation, Launch launch) {
    const int rows = test.rows;
    const int cols = test.cols;
    const float eps = test.eps;
    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr bool fp16 = std::is_same_v<T, __half>;
    constexpr double atol = fp32 ? 2e-5 : fp16 ? 1e-7 : 1e-38;
    constexpr double rtol = fp32 ? 2e-4 : fp16 ? 1e-3 : 5e-3;

    const size_t input_size =
        static_cast<size_t>(rows) * cols;

    // Host 数据
    std::vector<T> h_input(input_size);
    std::vector<T> h_weight(cols);
    std::vector<T> h_output(input_size);
    std::vector<double> h_reference(input_size);

    // 限制随机值的幅度，使各行平方和远小于 FP32 上限。
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (auto& x : h_input) {
        x = rmsnorm_from_float<T>(dist(rng) * test.input_scale);
    }

    for (auto& w : h_weight) {
        w = rmsnorm_from_float<T>(dist(rng));
    }

    // CPU 参考实现，使用 double 累加平方和
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;

        for (int c = 0; c < cols; ++c) {
            const double x = rmsnorm_to_float(h_input[static_cast<size_t>(r) * cols + c]);
            sum += x * x;
        }

        double inv_rms =
            1.0 / std::sqrt(sum / cols + eps);

        for (int c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;

            h_reference[idx] = static_cast<double>(rmsnorm_to_float(h_input[idx])) *
                               inv_rms * rmsnorm_to_float(h_weight[c]);
        }
    }

    // Device 内存
    T* d_input = nullptr;
    T* d_weight = nullptr;
    T* d_output = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    auto cleanup = [&]() {
        if (graph_exec) cudaGraphExecDestroy(graph_exec);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (d_input) cudaFree(d_input);
        if (d_weight) cudaFree(d_weight);
        if (d_output) cudaFree(d_output);
    };

    const size_t input_bytes = input_size * sizeof(T);
    const size_t weight_bytes = cols * sizeof(T);

    if (!check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&d_input),
                   input_bytes),
        "cudaMalloc(d_input)")) {
        cleanup();
        return false;
    }

    if (!check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&d_weight),
                   weight_bytes),
        "cudaMalloc(d_weight)")) {
        cleanup();
        return false;
    }

    if (!check_cuda(
        cudaMalloc(reinterpret_cast<void**>(&d_output),
                   input_bytes),
        "cudaMalloc(d_output)")) {
        cleanup();
        return false;
    }

    // Host -> Device
    if (!check_cuda(
        cudaMemcpy(d_input, h_input.data(),
                   input_bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(input)")) {
        cleanup();
        return false;
    }

    if (!check_cuda(
        cudaMemcpy(d_weight, h_weight.data(),
                   weight_bytes, cudaMemcpyHostToDevice),
        "cudaMemcpy(weight)")) {
        cleanup();
        return false;
    }

    // 三种类型的全 1 位模式都是 NaN，可以检测漏写的元素。
    if (!check_cuda(cudaMemset(d_output, 0xff, input_bytes), "cudaMemset(output)")) {
        cleanup();
        return false;
    }

    // Non-blocking stream 与默认 stream 独立，先等待输入拷贝完成。
    if (test.capture_stream &&
        (!check_cuda(cudaStreamSynchronize(nullptr), "cudaStreamSynchronize(input copies)") ||
         !check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags") ||
         !check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture"))) {
        cleanup();
        return false;
    }

    const cudaError_t launch_status = launch(
        d_input, d_weight, d_output, rows, cols, eps, stream);
    const bool launched = check_cuda(launch_status, implementation);

    if (test.capture_stream) {
        // 即使 API 返回错误，也要先结束 capture；图中只应有该 API 提交的工作。
        const bool captured = check_cuda(cudaStreamEndCapture(stream, &graph), "cudaStreamEndCapture");
        if (!launched || !captured || !has_kernel_node(graph) ||
            !check_cuda(cudaGraphInstantiate(&graph_exec, graph, 0), "cudaGraphInstantiate") ||
            !check_cuda(cudaGraphLaunch(graph_exec, stream), "cudaGraphLaunch")) {
            cleanup();
            return false;
        }
    }

    if (!launched || !check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(RMSNorm)")) {
        cleanup();
        return false;
    }

    // Device -> Host
    if (!check_cuda(
        cudaMemcpy(h_output.data(), d_output,
                   input_bytes, cudaMemcpyDeviceToHost),
        "cudaMemcpy(output)")) {
        cleanup();
        return false;
    }

    // 结果对比
    bool passed = true;
    double max_abs_error = 0.0f;
    size_t error_count = 0;

    for (size_t i = 0; i < input_size; ++i) {
        const double actual = rmsnorm_to_float(h_output[i]);
        const double diff = std::abs(actual - h_reference[i]);
        max_abs_error = std::max(max_abs_error, diff);

        const double tolerance = atol + rtol * std::abs(h_reference[i]);
        if (!std::isfinite(actual) ||
            diff > tolerance) {
            passed = false;
            ++error_count;

            if (error_count <= 5) {
                std::cerr
                    << "Mismatch at index " << i
                    << ", GPU = " << actual
                    << ", CPU = " << h_reference[i]
                    << ", diff = " << diff
                    << std::endl;
            }
        }
    }

    cleanup();

    std::cout
        << "[RMSNorm][" << dtype << "][" << implementation << "] " << test.name << ", Shape = ["
        << rows << ", " << cols << "] "
        << (passed ? "PASSED" : "FAILED")
        << ", Max Error = "
        << max_abs_error
        << ", Error Count = "
        << error_count
        << std::endl;

    return passed;
}

template <typename T>
bool run_type(const char* dtype) {
    const TestCase public_cases[] = {
        {1, 256}, {1, 1024}, {4, 768}, {8, 512}, {16, 1024},
        {32, 2048}, {64, 4096}, {128, 4096}, {256, 8192}, {32, 16384},
        {4, 1024, "zero input", 1e-6f, 0.0f},
        {4, 1024, "tiny input, small eps", 1e-12f, 1e-6f},
        {4, 1024, "large eps", 0.5f},
        {4, 1024, "non-blocking stream", 1e-6f, 1.0f, true},
    };
    const TestCase kernel_cases[] = {
        {1, 8}, {9, 136}, {8, 1024}, {3, 4096}, {9, 4104}, {3, 8192}, {3, 16384},
    };
    const struct {
        RMSNormImpl impl;
        const char* name;
    } implementations[] = {
        {RMSNormImpl::Naive, "Naive"},
        {RMSNormImpl::WarpShuffle, "WarpShuffle"},
        {RMSNormImpl::Vectorized, "Vectorized"},
        {RMSNormImpl::RegisterCache, "RegisterCache"},
        {RMSNormImpl::WarpMultiRow, "WarpMultiRow"},
        {RMSNormImpl::CachedBlock, "CachedBlock"},
    };

    bool passed = run_invalid_arguments_test<T>();
    std::cout << "[RMSNorm][" << dtype << "] Invalid arguments "
              << (passed ? "PASSED" : "FAILED") << '\n';
    std::mt19937 public_rng(1234);
    for (const auto& test : public_cases) {
        passed = run_rmsnorm_test<T>(
            test, public_rng, dtype, "Public", kernforge::rmsnorm<T>) && passed;
    }

    for (const auto& implementation : implementations) {
        const auto launch = [&](const T* input, const T* weight, T* output,
                                int rows, int cols, float eps, cudaStream_t stream) {
            return kernforge::detail::launch_rmsnorm(
                input, weight, output, rows, cols, eps, stream, implementation.impl);
        };
        std::mt19937 rng(1234);
        for (const auto& test : kernel_cases) {
            passed = run_rmsnorm_test<T>(test, rng, dtype, implementation.name, launch) && passed;
        }
    }

    return passed;
}

int main() {
    const bool fp32 = run_type<float>("FP32");
    const bool fp16 = run_type<__half>("FP16");
    const bool bf16 = run_type<__nv_bfloat16>("BF16");
    return fp32 && fp16 && bf16 ? 0 : 1;
}
