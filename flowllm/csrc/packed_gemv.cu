// CUDA packed GEMV. Same arithmetic as the CPU scalar loop:
// grouped int4 restores as code * scale + minimum.
// Built only when nvcc is available. CPU and MPS do not need this file.

#include <cuda_runtime.h>
#include <cstdint>

__global__ void int4_kernel(const float* x, const uint8_t* packed, const float* scale,
                            const float* zero, float* y, int N, int K, int packed_cols,
                            int group, int n_groups) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const uint8_t* bytes = packed + static_cast<long long>(row) * packed_cols;
    float acc = 0.f;
    for (int g = 0; g < n_groups; ++g) {
        int begin = g * group;
        int end = begin + group;
        if (end > K) end = K;
        float dot = 0.f;
        float sum = 0.f;
        for (int col = begin; col < end; ++col) {
            unsigned v = bytes[col >> 1];
            float code = (col & 1) ? static_cast<float>(v >> 4) : static_cast<float>(v & 15u);
            float xv = x[col];
            dot += code * xv;
            sum += xv;
        }
        int slot = row * n_groups + g;
        acc += scale[slot] * dot + zero[slot] * sum;
    }
    y[row] = acc;
}

__global__ void int8_kernel(const float* x, const int8_t* packed, const float* scale,
                            float* y, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    const int8_t* w = packed + static_cast<long long>(row) * K;
    float acc = 0.f;
    for (int col = 0; col < K; ++col) acc += static_cast<float>(w[col]) * x[col];
    y[row] = acc * scale[row];
}

extern "C" void flow_int4_cuda(const float* x, const uint8_t* packed, const float* scale,
                               const float* zero, float* y, int N, int K, int packed_cols,
                               int group, int n_groups, cudaStream_t stream) {
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    int4_kernel<<<blocks, threads, 0, stream>>>(x, packed, scale, zero, y, N, K, packed_cols, group, n_groups);
}

extern "C" void flow_int8_cuda(const float* x, const int8_t* packed, const float* scale,
                               float* y, int N, int K, cudaStream_t stream) {
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    int8_kernel<<<blocks, threads, 0, stream>>>(x, packed, scale, y, N, K);
}
