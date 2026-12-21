#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <ggml.h>
#include <stdexcept>
#include <string>

namespace qvl {
inline void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
inline void check(cublasStatus_t e) {
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(e));
}
constexpr int verify_max = 8;
struct Matrix {
    const void *data;
    ggml_type type;
    int rows, width;
};

struct Projection {
    cudaStream_t stream;
    cublasHandle_t blas;
    void *quant; // q8_1 decode inputs or FP16 prefill inputs
    void *tile;  // transient dequantized weight tile
    int tile_bytes;
    void prepare(const float *x, int width, int n);
    // Write Q8_1 directly for decode and draft verification. Only prefill uses norm.
    void norm_prepare(const float *x, const float *scale, float *norm, int n);
    // Prefill can assemble one logical matrix from a resident prefix and a streamed tail.
    void run(const Matrix &m, float *y, int n, bool add = false, int stride = 0, const Matrix *tail = nullptr);
    void ffn(const Matrix &gate, const Matrix &up, float *y, float *tmp, int n);
};
void rms(const float *x, const float *scale, float *out, int n, int width, cudaStream_t stream);
void add_feature(float *x, const float *feature, int n, cudaStream_t stream);
void greedy(const float *logits, int *out, int n, int vocab_size, cudaStream_t stream);
} // namespace qvl
