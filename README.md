# KernForge

High-Performance GPU Kernels for AI Inference

## CUDA 算子

### RMSNorm

对连续的 `[rows, cols]` 输入逐行做均方根归一化，再乘上各行共用的长度为 `cols` 的权重。六种实现均支持 FP32、FP16 和 BF16，计算使用 FP32，写回时转换为对应的输出类型。公开接口 `kernforge::rmsnorm<T>` 默认使用 `WarpMultiRow`。

#### Naive

每个 block 处理一行，使用共享内存做树形归约。适合作为入门实现和性能基线。

#### WarpShuffle

每个 block 处理一行。先用 shuffle 指令在 warp 内归约，再通过共享内存汇总各 warp 的结果。

#### Vectorized

在 `WarpShuffle` 的基础上使用 16 字节向量化读写。每次打包 4 个 FP32 元素或 8 个 FP16/BF16 元素。

#### RegisterCache

在 `Vectorized` 的基础上，每个线程在寄存器中保留第一遍读到的输入，写回阶段直接复用。行宽超过缓存容量时回退到 `Vectorized`。

#### WarpMultiRow

每个 warp 独立处理一行，每个 block 最多处理 8 行。平方和归约和归一化系数广播都在 warp 内完成。

#### CachedBlock

每个 block 用 128 个线程处理一行，使用 CUB 做 block 归约。线程将行首的一部分输入保存在寄存器中，其余部分分批读取。

**构建与执行**

从 `KernForge` 根目录运行以下命令。构建需要 CMake 3.24 或更高版本和 CUDA Toolkit。默认目标架构为 `SM 120`，可用 `-DCMAKE_CUDA_ARCHITECTURES=<架构编号>` 覆盖。运行测试和 benchmark 需要可用的 CUDA GPU。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
```

运行正确性测试。测试比较六种实现和三种数据类型的输出与 CPU FP64 参考值，也覆盖公开接口的参数检查和 CUDA Graph 调用。

```bash
ctest --test-dir build -R '^rmsnorm$' --output-on-failure
```

运行性能对比。终端会打印 `[1, 1024]`、`[256, 1024]` 和 `[256, 4096]` 三组形状下的平均耗时和加速比。

```bash
./build/bench_rmsnorm
```
