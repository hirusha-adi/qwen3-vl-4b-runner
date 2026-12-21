// The K-block formats, dequantizers and dp4a primitives come from the pinned
// ggml CUDA headers. Decode kernels specialize each supported matrix width.
#include "projection.h"
#include <algorithm>
#include <math_constants.h>
#include <ggml-cuda/vecdotq.cuh>
#include <ggml-cuda/dequantize.cuh>

namespace qvl {
namespace {
constexpr int hidden_width = 2560;
constexpr int vocabulary = 151936;

__device__ __forceinline__ void store_q8(float val, block_q8_1 *y, int i) {
    const float max_abs = warp_reduce_max<32>(fabsf(val));
    const float scale = max_abs / 127.f;
    const int q = max_abs == 0.f ? 0 : int(roundf(val / scale));
    const int sum = warp_reduce_sum<32, true>(q);
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = make_half2(scale, scale * sum);
}
__global__ void quant8(const float *x, block_q8_1 *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    store_q8(x[i], y, i);
}
__global__ void cast16(const float *x, half *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = __float2half(x[i]);
}
template <ggml_type T> __global__ void expand(const void *x, half *y) {
    const int block = blockIdx.x;
    if constexpr (T == GGML_TYPE_Q4_K) dequantize_q4_K(x, block, y + block * 256, threadIdx.x);
    if constexpr (T == GGML_TYPE_Q5_K) dequantize_q5_K(x, block, y + block * 256, threadIdx.x);
    if constexpr (T == GGML_TYPE_Q6_K) dequantize_q6_K(x, block, y + block * 256, threadIdx.x);
}

template <ggml_type T> __device__ __forceinline__ float dot(const void *w, const block_q8_1 *x, int b, int q) {
    if constexpr (T == GGML_TYPE_Q4_K) return vec_dot_q4_K_q8_1(w, x, b, q);
    if constexpr (T == GGML_TYPE_Q5_K) return vec_dot_q5_K_q8_1(w, x, b, q);
    if constexpr (T == GGML_TYPE_Q6_K) return vec_dot_q6_K_q8_1(w, x, b, q);
}

// A warp computes a complete row. Adjacent lanes consume two blocks per
// iteration. Short speculative windows reuse that weight row across columns.
template <ggml_type T, int K, int N, bool swiglu = false>
__global__ void gemv(const void *w, const block_q8_1 *__restrict__ x, float *__restrict__ y, int stride, bool add,
                     const void *up = nullptr) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    float g[N]{}, u[N]{};
#pragma unroll 2
    for (int b = lane / 16; b < K / 256; b += 2) {
        const int block = row * (K / 256) + b;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto *xx = x + i * (K / 32) + b * 8;
            g[i] += dot<T>(w, xx, block, (lane % 16) * 2);
            if constexpr (swiglu) u[i] += dot<T>(up, xx, block, (lane % 16) * 2);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float v = warp_reduce_sum<32>(g[i]);
        if constexpr (swiglu) v = (v / (1.f + __expf(-v))) * warp_reduce_sum<32>(u[i]);
        if (lane == 0) {
            const int idx = row + i * stride;
            y[idx] = add ? y[idx] + v : v;
        }
    }
}

template <ggml_type T, int K, bool swiglu>
void launch(const Matrix &m, const block_q8_1 *x, float *y, int n, int stride, bool add, cudaStream_t s,
            const void *up = nullptr) {
    constexpr int warps = 4;
    // Keep the same per-lane block order and warp reduction for all
    // columns. Regrouping Q4_K partial sums can flip close predictions.
    auto go = [&]<int N>() {
        gemv<T, K, N, swiglu><<<m.rows / warps, 32 * warps, 0, s>>>(m.data, x, y, stride, add, up);
    };
    switch (n) {
    case 1:
        return go.template operator()<1>();
    case 2:
        return go.template operator()<2>();
    case 3:
        return go.template operator()<3>();
    case 4:
        return go.template operator()<4>();
    case 5:
        return go.template operator()<5>();
    case 6:
        return go.template operator()<6>();
    case 7:
        return go.template operator()<7>();
    case 8:
        return go.template operator()<8>();
    default:
        throw std::logic_error("Invalid verification width");
    }
}
__global__ void add_feature_kernel(float *x, const float *feature) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] += feature[i];
}
__global__ void activation(float *gate, const float *up) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float g = gate[i];
    gate[i] = g / (1.f + __expf(-g)) * up[i];
}
template <bool pack>
__global__ void norm_kernel(const float *x, const float *scale, float *out, block_q8_1 *quant) {
    __shared__ float sums[8];
    int t = threadIdx.x;
    if constexpr (pack)
        x += blockIdx.y * hidden_width;
    else {
        x += blockIdx.x * hidden_width;
        out += blockIdx.x * hidden_width;
    }
    constexpr int count = hidden_width / 256;
    float val[count];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < count; j++) {
        val[j] = x[t + 256 * j];
        sum = fmaf(val[j], val[j], sum);
    }
    sum = warp_reduce_sum<32>(sum);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    float inv = rsqrtf(warp_reduce_sum<32>(t % 32 < 8 ? sums[t % 32] : 0.f) / hidden_width + 1.e-6f);
    if constexpr (pack) {
        // As in Basalt's Gemma 4 input kernel, blocks share the read-only
        // row and compute its RMS independently. Each packs just its slice.
        const int i = blockIdx.x * 256 + t;
        store_q8(x[i] * inv * scale[i], quant, blockIdx.y * hidden_width + i);
    } else {
#pragma unroll
        for (int j = 0; j < count; j++) out[t + 256 * j] = val[j] * inv * scale[t + 256 * j];
    }
}
__device__ void reduce_best(float &v, int &id) {
    for (int d = 16; d; d >>= 1) {
        float b = __shfl_xor_sync(0xffffffff, v, d);
        int j = __shfl_xor_sync(0xffffffff, id, d);
        if (b > v || (b == v && j < id)) {
            v = b;
            id = j;
        }
    }
}
template <int size, int parts> __global__ void best(const float *logits, int *out, const int *ids, float *values) {
    __shared__ float scores[8];
    __shared__ int tokens[8];
    const int row = blockIdx.y;
    const int t = threadIdx.x;
    float v = -CUDART_INF_F;
    int id = INT_MAX;
    for (int j = blockIdx.x * 256 + t; j < size; j += parts * 256) {
        const int i = row * size + j;
        const float cur = logits[i];
        const int tok = ids ? ids[i] : j;
        if (cur > v || (cur == v && tok < id)) {
            v = cur;
            id = tok;
        }
    }
    reduce_best(v, id);
    if (t % 32 == 0) {
        scores[t / 32] = v;
        tokens[t / 32] = id;
    }
    __syncthreads();
    if (t < 32) {
        v = t < 8 ? scores[t] : -CUDART_INF_F;
        id = t < 8 ? tokens[t] : INT_MAX;
        reduce_best(v, id);
        if (t == 0) {
            out[row * parts + blockIdx.x] = id;
            if (values) values[row * parts + blockIdx.x] = v;
        }
    }
}

} // namespace

void add_feature(float *x, const float *feature, int n, cudaStream_t stream) {
    add_feature_kernel<<<n * hidden_width / 256, 256, 0, stream>>>(x, feature);
}
void greedy(const float *logits, int *out, int n, int vocab_size, cudaStream_t stream) {
    if (vocab_size != vocabulary && vocab_size != 32000) throw std::logic_error("Unexpected vocabulary size");
    // Caller provides (1+2*128) ints of scratch per row.
    int *ids = out + n;
    float *scores = reinterpret_cast<float *>(ids + 128 * n);
    if (vocab_size == vocabulary)
        best<vocabulary, 128><<<dim3(128, n), 256, 0, stream>>>(logits, ids, nullptr, scores);
    else
        best<32000, 128><<<dim3(128, n), 256, 0, stream>>>(logits, ids, nullptr, scores);
    best<128, 1><<<dim3(1, n), 256, 0, stream>>>(scores, out, ids, nullptr);
}
void rms(const float *x, const float *scale, float *out, int n, int width, cudaStream_t stream) {
    if (width != hidden_width) throw std::logic_error("Unexpected RMS norm width");
    norm_kernel<false><<<n, 256, 0, stream>>>(x, scale, out, nullptr);
}
void Projection::norm_prepare(const float *x, const float *scale, float *norm, int n) {
    if (n <= verify_max) {
        norm_kernel<true>
            <<<dim3(hidden_width / 256, n), 256, 0, stream>>>(x, scale, nullptr, static_cast<block_q8_1 *>(quant));
    } else {
        rms(x, scale, norm, n, hidden_width, stream);
        prepare(norm, hidden_width, n);
    }
}
void Projection::prepare(const float *x, int width, int n) {
    if (n <= verify_max)
        quant8<<<width * n / 256, 256, 0, stream>>>(x, static_cast<block_q8_1 *>(quant));
    else
        cast16<<<width * n / 256, 256, 0, stream>>>(x, (half *)quant);
}

void Projection::run(const Matrix &m, float *y, int n, bool add, int stride, const Matrix *tail) {
    if (tail && (n <= verify_max || tail->width != m.width || tail->type != m.type))
        throw std::logic_error("Invalid prefill matrix tail");
    const int total_rows = m.rows + (tail ? tail->rows : 0);
    if (!stride) stride = total_rows;
    if (n <= verify_max) {
        auto run_typed = [&]<ggml_type T>() {
            const auto *x = static_cast<const block_q8_1 *>(quant);
            if (m.width == hidden_width)
                launch<T, hidden_width, false>(m, x, y, n, stride, add, stream);
            else if (m.width == 4096) // 32 attention heads of width 128
                launch<T, 4096, false>(m, x, y, n, stride, add, stream);
            else if (m.width == 9728)
                launch<T, 9728, false>(m, x, y, n, stride, add, stream);
            else
                throw std::logic_error("Unexpected projection width");
        };
        switch (m.type) {
        case GGML_TYPE_Q4_K:
            return run_typed.operator()<GGML_TYPE_Q4_K>();
        case GGML_TYPE_Q5_K:
            return run_typed.operator()<GGML_TYPE_Q5_K>();
        case GGML_TYPE_Q6_K:
            return run_typed.operator()<GGML_TYPE_Q6_K>();
        default:
            throw std::logic_error("bad projection type");
        }
    }

    // Large prompts amortize a transient FP16 tile over every input column.
    const int k = m.width;
    const int chunk = tile_bytes / (2 * k) / 32 * 32;
    if (!chunk) throw std::logic_error("missing prefill workspace");
    const auto row_bytes = ggml_row_size(m.type, k);
    auto unpack = [&](const Matrix &part, int offset, int rows, half *dst) {
        const void *ptr = static_cast<const char *>(part.data) + offset * row_bytes;
        int blocks = rows * k / 256;
        switch (m.type) {
        case GGML_TYPE_Q4_K:
            expand<GGML_TYPE_Q4_K><<<blocks, 32, 0, stream>>>(ptr, dst);
            break;
        case GGML_TYPE_Q5_K:
            expand<GGML_TYPE_Q5_K><<<blocks, 64, 0, stream>>>(ptr, dst);
            break;
        case GGML_TYPE_Q6_K:
            expand<GGML_TYPE_Q6_K><<<blocks, 64, 0, stream>>>(ptr, dst);
            break;
        default:
            throw std::logic_error("bad projection type");
        }
    };
    // cuBLAS may choose a different reduction order for different output
    // dimensions. Preserve the same tile boundaries even when a weight is split.
    for (int i = 0; i < total_rows; i += chunk) {
        const int rows = std::min(chunk, total_rows - i);
        const int prefix = std::clamp(m.rows - i, 0, rows);
        auto *dst = static_cast<half *>(tile);
        if (prefix) unpack(m, i, prefix, dst);
        if (prefix < rows) unpack(*tail, i + prefix - m.rows, rows - prefix, dst + prefix * k);
        const float one = 1, beta = add ? 1 : 0;
        check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, k, &one, tile, CUDA_R_16F, k, quant, CUDA_R_16F,
                           k, &beta, y + i, CUDA_R_32F, stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}
void Projection::ffn(const Matrix &gate, const Matrix &up, float *y, float *tmp, int n) {
    if (n <= verify_max && gate.type == GGML_TYPE_Q4_K && up.type == gate.type) {
        const auto *x = static_cast<const block_q8_1 *>(quant);
        launch<GGML_TYPE_Q4_K, hidden_width, true>(gate, x, y, n, gate.rows, false, stream, up.data);
    } else {
        run(gate, y, n);
        run(up, tmp, n);
        activation<<<n * gate.rows / 256, 256, 0, stream>>>(y, tmp);
    }
}
} // namespace qvl
