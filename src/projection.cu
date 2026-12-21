// The K-block formats, dequantizers and dp4a primitives come from the pinned
// ggml CUDA headers. Decode kernels specialize each supported matrix width.
#include "projection.h"
#include <math_constants.h>
#include <ggml-cuda/vecdotq.cuh>
#include <ggml-cuda/dequantize.cuh>

namespace qvl {
namespace {
constexpr int hidden_width = 2560;
constexpr int vocabulary = 151936;

template <bool packets> __device__ __forceinline__ void store_q8(float val, block_q8_1 *y, int i, int k) {
    const float max_abs = warp_reduce_max<32>(fabsf(val));
    const float scale = max_abs / 127.f;
    const int q = max_abs == 0.f ? 0 : int(roundf(val / scale));
    const int sum = warp_reduce_sum<32, true>(q);
    if constexpr (packets) {
        // Interleave 16-byte slices of paired activation groups. Every lane
        // consumes one aligned 32-byte load and its preconverted metadata.
        const int j = i - blockIdx.y * k;
        const int dst = (j & ~48) | ((j & 16) << 1) | ((j & 32) >> 1);
        auto *col = reinterpret_cast<int8_t *>(y + gridDim.y * (k / 32)) + blockIdx.y * (k + k / 2);
        col[dst] = q;
        const int partial = warp_reduce_sum<16>(q);
        if (j % 16 == 0)
            reinterpret_cast<float2 *>(col + k)[dst / 16] = make_float2(__half2float(__float2half(scale)), partial);
    }
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = make_half2(scale, scale * sum);
}
template <bool packets> __global__ void quant8(const float *x, block_q8_1 *y, int k) {
    const int i = blockIdx.y * k + blockIdx.x * blockDim.x + threadIdx.x;
    store_q8<packets>(x[i], y, i, k);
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

// Q4_K packets pair 32 low nibbles with 32 high nibbles. One lane
// consumes half a packet in a single aligned 128-bit read, with the
// corresponding activation sums prepared once per 16 values.
struct Packet {
    int4 data;
    float d, m;
    int sc, mn;
    __device__ __forceinline__ Packet(const void *w, int block, int packet) {
        const int4 *p = static_cast<const int4 *>(w) + 9 * block;
        const int4 h = p[0];
        data = p[1 + packet];
        const auto dm = __half22float2(__halves2half2(__ushort_as_half(h.x), __ushort_as_half(h.x >> 16)));
        d = dm.x;
        m = dm.y;
        const int shift = (packet & 2) * 8;
        const unsigned a = unsigned(h.y) >> shift;
        const unsigned b = unsigned(h.z) >> shift;
        const unsigned c = unsigned(h.w) >> shift;
        sc = packet < 4 ? a & 0x3f3f : (c & 0x0f0f) | ((a & 0xc0c0) >> 2);
        mn = packet < 4 ? b & 0x3f3f : ((c >> 4) & 0x0f0f) | ((b & 0xc0c0) >> 2);
    }
    template <int shift> __device__ __forceinline__ int product(int4 x) const {
        int dot = 0;
        dot = __dp4a((data.x >> shift) & 0x0f0f0f0f, x.x, dot);
        dot = __dp4a((data.y >> shift) & 0x0f0f0f0f, x.y, dot);
        dot = __dp4a((data.z >> shift) & 0x0f0f0f0f, x.z, dot);
        return __dp4a((data.w >> shift) & 0x0f0f0f0f, x.w, dot);
    }
    __device__ __forceinline__ float eval(int4 x0, int4 x1, float2 a, float2 b) const {
        const float lo = product<0>(x0) * (sc & 255);
        const float hi = product<4>(x1) * (sc >> 8);
        const float offset = a.x * (a.y * (mn & 255)) + b.x * (b.y * (mn >> 8));
        return d * (a.x * lo + b.x * hi) - m * offset;
    }
};
template <int K, int N, bool swiglu>
__global__ void gemv4(const void *w, const char *__restrict__ x, float *__restrict__ y, int stride, bool add,
                      const void *up) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int packet = lane % 8;
    float g[N]{}, u[N]{};
#pragma unroll 2
    for (int b = lane / 8; b < K / 256; b += 4) {
        const int block = row * (K / 256) + b;
        const int off = b * 8 + packet;
        Packet gate(w, block, packet);
        Packet other(swiglu ? up : w, block, packet);
#pragma unroll
        for (int i = 0; i < N; i++) {
            const char *col = x + i * (K + K / 2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 13000
            const auto pair = reinterpret_cast<const ulonglong4_32a *>(col)[off];
            const int4 lo = make_int4(pair.x, pair.x >> 32, pair.y, pair.y >> 32);
            const int4 hi = make_int4(pair.z, pair.z >> 32, pair.w, pair.w >> 32);
#else
            const int4 *q = reinterpret_cast<const int4 *>(col) + off * 2;
            const int4 lo = q[0], hi = q[1];
#endif
            const float4 m = reinterpret_cast<const float4 *>(col + K)[off];
            const float2 a = make_float2(m.x, m.y), v = make_float2(m.z, m.w);
            g[i] += gate.eval(lo, hi, a, v);
            if constexpr (swiglu) u[i] += other.eval(lo, hi, a, v);
        }
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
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
    // Read each weight only once even when the draft is 5, 6 or 7 tokens.
    auto go = [&]<int N>() {
        if constexpr (T == GGML_TYPE_Q4_K && N >= 2) {
            const char *cols = reinterpret_cast<const char *>(x + N * (K / 32));
            gemv4<K, N, swiglu><<<m.rows / warps, 32 * warps, 0, s>>>(m.data, cols, y, stride, add, up);
        } else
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
template <bool pack, bool packets = false>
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
        store_q8<packets>(x[i] * inv * scale[i], quant, blockIdx.y * hidden_width + i, hidden_width);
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
    if (vocab_size != vocabulary) throw std::logic_error("Unexpected vocabulary size");
    // Caller provides (1+2*128) ints of scratch per row.
    int *ids = out + n;
    float *scores = reinterpret_cast<float *>(ids + 128 * n);
    best<vocabulary, 128><<<dim3(128, n), 256, 0, stream>>>(logits, ids, nullptr, scores);
    best<128, 1><<<dim3(1, n), 256, 0, stream>>>(scores, out, ids, nullptr);
}
void rms(const float *x, const float *scale, float *out, int n, int width, cudaStream_t stream) {
    if (width != hidden_width) throw std::logic_error("Unexpected RMS norm width");
    norm_kernel<false><<<n, 256, 0, stream>>>(x, scale, out, nullptr);
}
void Projection::norm_prepare(const float *x, const float *scale, float *norm, int n) {
    if (n == 1) {
        norm_kernel<true>
            <<<hidden_width / 256, 256, 0, stream>>>(x, scale, nullptr, static_cast<block_q8_1 *>(quant));
    } else if (n <= verify_max) {
        norm_kernel<true, true>
            <<<dim3(hidden_width / 256, n), 256, 0, stream>>>(x, scale, nullptr, static_cast<block_q8_1 *>(quant));
    } else {
        rms(x, scale, norm, n, hidden_width, stream);
        prepare(norm, hidden_width, n);
    }
}
void Projection::prepare(const float *x, int width, int n) {
    if (n == 1)
        quant8<false><<<width / 256, 256, 0, stream>>>(x, (block_q8_1 *)quant, width);
    else if (n <= verify_max)
        quant8<true><<<dim3(width / 256, n), 256, 0, stream>>>(x, (block_q8_1 *)quant, width);
    else
        cast16<<<width * n / 256, 256, 0, stream>>>(x, (half *)quant);
}

void Projection::run(const Matrix &m, float *y, int n, bool add, int stride) {
    if (!stride) stride = m.rows;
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
    for (int i = 0; i < m.rows; i += chunk) {
        int rows = std::min(chunk, m.rows - i);
        const void *ptr = (const char *)m.data + i * ggml_row_size(m.type, k);
        int blocks = rows * k / 256;
        switch (m.type) {
        case GGML_TYPE_Q4_K:
            expand<GGML_TYPE_Q4_K><<<blocks, 32, 0, stream>>>(ptr, (half *)tile);
            break;
        case GGML_TYPE_Q5_K:
            expand<GGML_TYPE_Q5_K><<<blocks, 64, 0, stream>>>(ptr, (half *)tile);
            break;
        case GGML_TYPE_Q6_K:
            expand<GGML_TYPE_Q6_K><<<blocks, 64, 0, stream>>>(ptr, (half *)tile);
            break;
        default:
            throw std::logic_error("bad projection type");
        }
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
