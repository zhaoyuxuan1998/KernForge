
#include "kernforge/norm/rmsnorm.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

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
};

template <typename T>
struct TypeOps;

template <>
struct TypeOps<__half> {
    static __half from_float(float v) {
        return __float2half_rn(v);
    }

    static float to_float(__half v) {
        return __half2float(v);
    }
};

template <>
struct TypeOps<__nv_bfloat16> {
    static __nv_bfloat16 from_float(float v) {
        return __float2bfloat16_rn(v);
    }

    static float to_float(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
};

template <typename T>
bool run_rmsnorm_test(
        const TestCase& test,
        std::mt19937& rng,
        const char* dtype,
        float atol,
        float rtol) {

    const int rows = test.rows;
    const int cols = test.cols;
    const float eps = test.eps;

    const size_t input_size =
        static_cast<size_t>(rows) * cols;

    std::vector<T> h_input(input_size);
    std::vector<T> h_weight(cols);
    std::vector<T> h_output(input_size);
    std::vector<double> h_reference(input_size);

    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (auto& x : h_input) {
        x = TypeOps<T>::from_float(dist(rng));
    }

    for (auto& w : h_weight) {
        w = TypeOps<T>::from_float(dist(rng));
    }

    // CPU FP64 reference based on quantized inputs.
    for (int r = 0; r < rows; ++r) {
        double sum = 0.0;

        for (int c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;
            const double x = TypeOps<T>::to_float(h_input[idx]);
            sum += x * x;
        }

        const double inv_rms =
            1.0 / std::sqrt(sum / cols + eps);

        for (int c = 0; c < cols; ++c) {
            const size_t idx = static_cast<size_t>(r) * cols + c;

            const double x = TypeOps<T>::to_float(h_input[idx]);
            const double w = TypeOps<T>::to_float(h_weight[c]);

            h_reference[idx] = x * inv_rms * w;
        }
    }

    T* d_input = nullptr;
    T* d_weight = nullptr;
    T* d_output = nullptr;

    const size_t input_bytes = input_size * sizeof(T);
    const size_t weight_bytes = static_cast<size_t>(cols) * sizeof(T);

    auto cleanup = [&]() {
        if (d_input) cudaFree(d_input);
        if (d_weight) cudaFree(d_weight);
        if (d_output) cudaFree(d_output);
    };

    if (!check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_input),
                               input_bytes), "cudaMalloc(input)") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_weight),
                               weight_bytes), "cudaMalloc(weight)") ||
        !check_cuda(cudaMalloc(reinterpret_cast<void**>(&d_output),
                               input_bytes), "cudaMalloc(output)")) {
        cleanup();
        return false;
    }

    if (!check_cuda(cudaMemcpy(d_input, h_input.data(),
                               input_bytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy(input)") ||
        !check_cuda(cudaMemcpy(d_weight, h_weight.data(),
                               weight_bytes, cudaMemcpyHostToDevice),
                    "cudaMemcpy(weight)") ||
        !check_cuda(cudaMemset(d_output, 0xff, input_bytes),
                    "cudaMemset(output)")) {
        cleanup();
        return false;
    }

    const cudaError_t launch_status = kernforge::rmsnorm(
        d_input, d_weight, d_output, rows, cols, eps);

    if (!check_cuda(launch_status, "kernforge::rmsnorm") ||
        !check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize") ||
        !check_cuda(cudaMemcpy(h_output.data(), d_output,
                               input_bytes, cudaMemcpyDeviceToHost),
                    "cudaMemcpy(output)")) {
        cleanup();
        return false;
    }

    bool passed = true;
    double max_abs_error = 0.0;
    size_t error_count = 0;

    for (size_t i = 0; i < input_size; ++i) {
        const double actual = TypeOps<T>::to_float(h_output[i]);
        const double diff = std::abs(actual - h_reference[i]);
        const double tolerance =
            atol + rtol * std::abs(h_reference[i]);

        max_abs_error = std::max(max_abs_error, diff);

        if (!std::isfinite(actual) || diff > tolerance) {
            passed = false;
            ++error_count;

            if (error_count <= 5) {
                std::cerr << "Mismatch at index " << i
                          << ", GPU = " << actual
                          << ", CPU = " << h_reference[i]
                          << ", diff = " << diff << '\n';
            }
        }
    }

    cleanup();

    std::cout << "[RMSNorm][" << dtype << "] "
              << test.name << ", Shape = ["
              << rows << ", " << cols << "] "
              << (passed ? "PASSED" : "FAILED")
              << ", Max Error = " << max_abs_error
              << ", Error Count = " << error_count
              << std::endl;

    return passed;
}

int main() {
    const std::vector<TestCase> test_cases = {
        {1, 256},
        {8, 1024},
        {32, 4096},
        {64, 8192},
        {32, 16384}
    };

    std::mt19937 rng(1234);
    size_t passed_count = 0;

    for (const auto& test : test_cases) {
        if (run_rmsnorm_test<__half>(
                test, rng, "FP16", 2e-3f, 2e-3f)) {
            ++passed_count;
        }

        if (run_rmsnorm_test<__nv_bfloat16>(
                test, rng, "BF16", 2e-2f, 2e-2f)) {
            ++passed_count;
        }
    }

    const size_t total = test_cases.size() * 2;

    std::cout << "\n================================\n";
    std::cout << "RMSNorm Half Test Summary\n";
    std::cout << "Passed: " << passed_count
              << " / " << total << std::endl;
    std::cout << "================================\n";

    return passed_count == total ? 0 : 1;
}
