// Host side of the CUDA packed GEMV. Compiled only when nvcc is present
// and FLOWLLM_CUDA_GEMV=1. The launch uses the current PyTorch stream.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

extern "C" void flow_int4_cuda(const float* x, const uint8_t* packed, const float* scale,
                               const float* zero, float* y, int N, int K, int packed_cols,
                               int group, int n_groups, cudaStream_t stream);
extern "C" void flow_int8_cuda(const float* x, const int8_t* packed, const float* scale,
                               float* y, int N, int K, cudaStream_t stream);

static torch::Tensor int4(torch::Tensor x, torch::Tensor packed, torch::Tensor scale,
                          torch::Tensor zero, int64_t group) {
    x = x.contiguous().to(torch::kFloat);
    auto blob = packed.contiguous();
    auto sc = scale.contiguous().to(torch::kFloat);
    auto z = zero.contiguous().to(torch::kFloat);
    const int B = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(blob.size(0));
    const int groups = static_cast<int>(sc.size(1));
    auto y = torch::empty({B, N}, x.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (int b = 0; b < B; ++b) {
        flow_int4_cuda(
            x.data_ptr<float>() + static_cast<long long>(b) * K,
            static_cast<const uint8_t*>(blob.data_ptr()),
            sc.data_ptr<float>(),
            z.data_ptr<float>(),
            y.data_ptr<float>() + static_cast<long long>(b) * N,
            N, K, static_cast<int>(blob.size(1)), static_cast<int>(group), groups, stream);
    }
    return y;
}

static torch::Tensor int8(torch::Tensor x, torch::Tensor packed, torch::Tensor scale) {
    x = x.contiguous().to(torch::kFloat);
    auto blob = packed.contiguous();
    auto sc = scale.contiguous().to(torch::kFloat);
    const int B = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(blob.size(0));
    auto y = torch::empty({B, N}, x.options());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    for (int b = 0; b < B; ++b) {
        flow_int8_cuda(
            x.data_ptr<float>() + static_cast<long long>(b) * K,
            static_cast<const int8_t*>(blob.data_ptr()),
            sc.data_ptr<float>(),
            y.data_ptr<float>() + static_cast<long long>(b) * N,
            N, K, stream);
    }
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4", &int4);
    m.def("int8", &int8);
}
