#include "eagle.h"
#include "eagle_weights.h"
#include "attention.h"
#include "projection.h"

#include <cuda_bf16.h>
#include <algorithm>
#include <bit>
#include <vector>

namespace qvl {
namespace {
using BF = __nv_bfloat16;
constexpr int H = 2560, Q = 4096, K = 1024, F = 9728, V = 32000;

struct Storage {
    std::vector<void *> buffers;
    cublasHandle_t blas = nullptr;
    ~Storage() {
        if (blas) cublasDestroy(blas);
        for (auto p : buffers) cudaFree(p);
    }
    template <class T> T *allocate(size_t count, const void *host = nullptr) {
        T *p = nullptr;
        check(cudaMalloc(&p, count * sizeof(T)));
        buffers.push_back(p);
        if (host) check(cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
};

__global__ void convert(const float *x, BF *y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    y[i] = __float2bfloat16(x[i]);
}
__global__ void silu(float *x, const float *up) {
    int i = blockIdx.x * 256 + threadIdx.x;
    float v = x[i];
    x[i] = (v / (1.f + __expf(-v))) * up[i];
}
__global__ void set_position(int *p, int pos) { *p = pos; }
// Stream each BF16 weight once and reuse it across short accepted prefixes.
template <int N> __global__ void gemv(const BF *w, const float *x, float *y, int width, bool add) {
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    float sums[N]{};
    for (int j = lane * 8; j < width; j += 256) {
        const int4 packet = reinterpret_cast<const int4 *>(w + row * width)[j / 8];
        const auto *values = reinterpret_cast<const BF *>(&packet);
#pragma unroll
        for (int i = 0; i < N; ++i) {
#pragma unroll
            for (int q = 0; q < 8; ++q) sums[i] += __bfloat162float(values[q]) * x[i * width + j + q];
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float sum = sums[i];
        for (int delta = 16; delta; delta >>= 1) sum += __shfl_down_sync(0xffffffff, sum, delta);
        if (lane == 0) {
            int idx = i * (gridDim.x * 4) + row;
            y[idx] = add ? y[idx] + sum : sum;
        }
    }
}
__global__ void combine(const float *embedding, const float *hidden, float *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = (i / H) * (2 * H) + i % H;
    out[j] = embedding[i];
    out[j + H] = hidden[i];
}
} // namespace

struct Eagle::Impl {
    Storage mem;
    cudaStream_t s;
    int capacity;
    std::vector<int> tokens;
    const BF *fc, *q, *k, *v, *o, *gate, *up, *down, *head;
    const float *in_norm, *hidden_norm, *post_norm, *final_norm;
    float *features, *emb, *states, *a, *b, *in, *query, *key, *value, *mix, *scores, *work, *rec;
    BF *packed;
    int *position, *ids;
    void *cache;
    int pending = -1;

    Impl(const std::string &path, int ctx, int batch, cudaStream_t stream) : s(stream), capacity(ctx) {
        EagleWeights model(path);
        tokens = std::move(model.tokens);
        auto matrix = [&](const char *name, size_t count) { return mem.allocate<BF>(count, model.get(name)); };
        auto norm = [&](const char *name) {
            const auto *src = model.get(name);
            std::vector<float> f(H);
            for (int i = 0; i < H; ++i) f[i] = std::bit_cast<float>(uint32_t(src[i]) << 16);
            return mem.allocate<float>(H, f.data());
        };
        fc = matrix("fc.weight", 3 * H * H);
        q = matrix("midlayer.self_attn.q_proj.weight", 2 * H * Q);
        k = matrix("midlayer.self_attn.k_proj.weight", 2 * H * K);
        v = matrix("midlayer.self_attn.v_proj.weight", 2 * H * K);
        o = matrix("midlayer.self_attn.o_proj.weight", Q * H);
        gate = matrix("midlayer.mlp.gate_proj.weight", H * F);
        up = matrix("midlayer.mlp.up_proj.weight", H * F);
        down = matrix("midlayer.mlp.down_proj.weight", H * F);
        head = matrix("lm_head.weight", V * H);
        in_norm = norm("midlayer.input_layernorm.weight");
        hidden_norm = norm("midlayer.hidden_norm.weight");
        post_norm = norm("midlayer.post_attention_layernorm.weight");
        final_norm = norm("norm.weight");
        features = mem.allocate<float>(batch * 3 * H);
        emb = mem.allocate<float>(batch * H);
        states = mem.allocate<float>((batch + 1) * H);
        rec = mem.allocate<float>(H);
        a = mem.allocate<float>(std::max(batch * H, F));
        b = mem.allocate<float>(std::max(batch * H, F));
        in = mem.allocate<float>(batch * 2 * H);
        packed = mem.allocate<BF>(std::max(batch * 3 * H, F));
        query = mem.allocate<float>(Q);
        key = mem.allocate<float>(batch * K);
        value = mem.allocate<float>(batch * K);
        mix = mem.allocate<float>(Q);
        scores = mem.allocate<float>(V);
        work = mem.allocate<float>(attn_work_floats(ctx, 1));
        ids = mem.allocate<int>(257);
        position = mem.allocate<int>(1);
        cache = mem.allocate<char>(kv_bytes(ctx, 16));
        if (batch > 4) {
            check(cublasCreate(&mem.blas));
            check(cublasSetStream(mem.blas, s));
        }
    }
    void mul(const BF *w, const float *x, float *y, int rows, int width, int n, bool add = false) {
        switch (n) {
        case 1:
            return gemv<1><<<rows / 4, 128, 0, s>>>(w, x, y, width, add);
        case 2:
            return gemv<2><<<rows / 4, 128, 0, s>>>(w, x, y, width, add);
        case 3:
            return gemv<3><<<rows / 4, 128, 0, s>>>(w, x, y, width, add);
        case 4:
            return gemv<4><<<rows / 4, 128, 0, s>>>(w, x, y, width, add);
        }
        const float one = 1, beta = add ? 1 : 0;
        convert<<<n * width / 256, 256, 0, s>>>(x, packed);
        check(cublasGemmEx(mem.blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, width, &one, w, CUDA_R_16BF, width, packed,
                           CUDA_R_16BF, width, &beta, y, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void attend(int pos, const float *input, const float *state, int n, bool output) {
        rms(input, in_norm, a, n, H, s);
        rms(state, hidden_norm, b, n, H, s);
        combine<<<n * H / 256, 256, 0, s>>>(a, b, in);
        set_position<<<1, 1, 0, s>>>(position, pos);
        if (output) mul(q, in, query, Q, 2 * H, n);
        mul(k, in, key, K, 2 * H, n);
        mul(v, in, value, K, 2 * H, n);
        eagle_attention(output ? query : nullptr, key, value, cache, capacity, position, work,
                        output ? mix : nullptr, n, s);
    }
    // Each EAGLE row pairs target features at t with the actual embedding at t+1.
    // Only materialize the kept prefix, after any rejected target rows have been discarded.
    void settle(int pos) {
        if (pending < 0) return;
        const int n = pos - pending;
        if (n < 1) throw std::logic_error("Missing target prefix");
        mul(fc, features, states + H, H, 3 * H, n);
        const int skip = int(pending == 0);
        if (n > skip) attend(pending + skip - 1, emb + skip * H, states + skip * H, n - skip, false);
        check(cudaMemcpyAsync(states, states + n * H, H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        pending = -1;
    }
    int predict(int pos, int step, const float *embedding) {
        if (!step) {
            settle(pos);
            check(cudaMemcpyAsync(rec, states, H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        check(cudaMemcpyAsync(emb, embedding, H * sizeof(float), cudaMemcpyHostToDevice, s));
        attend(pos - 1 + step, emb, rec, 1, true);
        mul(o, mix, rec, H, Q, 1, true);
        rms(rec, post_norm, in, 1, H, s);
        mul(gate, in, a, F, H, 1);
        mul(up, in, b, F, H, 1);
        silu<<<F / 256, 256, 0, s>>>(a, b);
        mul(down, a, rec, H, F, 1, true);
        rms(rec, final_norm, in, 1, H, s);
        mul(head, in, scores, V, H, 1);
        greedy(scores, ids, 1, V, s);
        int id = -1;
        check(cudaMemcpyAsync(&id, ids, sizeof(int), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        return tokens.at(id);
    }
};
Eagle::Eagle(const std::string &path, int context, int batch, cudaStream_t stream)
    : impl(std::make_unique<Impl>(path, context, batch, stream)) {}
Eagle::~Eagle() = default;
void Eagle::reset() { impl->pending = -1; }
void Eagle::begin(int pos) {
    impl->settle(pos);
    impl->pending = pos;
}
void Eagle::capture(int layer, const float *x, int n) {
    if (!layer) check(cudaMemcpyAsync(impl->emb, x, n * H * sizeof(float), cudaMemcpyDeviceToDevice, impl->s));
    int which = layer == 2 ? 0 : layer == 18 ? 1 : layer == 33 ? 2 : -1;
    if (which >= 0)
        check(cudaMemcpy2DAsync(impl->features + which * H, 3 * H * sizeof(float), x, H * sizeof(float),
                                H * sizeof(float), n, cudaMemcpyDeviceToDevice, impl->s));
}
int Eagle::predict(int pos, int step, const float *embedding) { return impl->predict(pos, step, embedding); }
} // namespace qvl
