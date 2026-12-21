#include "eagle.h"
#include "eagle_weights.h"
#include "attention.h"
#include "projection.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <vector>

namespace qvl {
namespace {
using BF = __nv_bfloat16;
constexpr int H = 2560, Q = 4096, K = 1024, F = 9728, V = 32000;

struct Storage {
    std::vector<void *> buffers;
    ~Storage() {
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

// Q8 is local to the proposal model. Groups of 32 contiguous elements share
// a symmetric scale. Separate arrays keep every int4 load naturally aligned.
struct Q8 {
    int8_t *data;
    half *scale;
};
constexpr size_t q8_bytes(size_t count) { return count + count / 32 * sizeof(half); }
// Feature projection, Q/K/V, attention output, gate/up/down and vocabulary.
constexpr size_t packed_bytes = q8_bytes(size_t(H) * (3 * H + 2 * (Q + 2 * K) + Q + 3 * F + V));
Q8 allocate_q8(Storage &mem, size_t count) { return {mem.allocate<int8_t>(count), mem.allocate<half>(count / 32)}; }
template <typename T> __global__ void quantize(const T *x, Q8 dst, int offset = 0) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float value = float(x[i]);
    float peak = fabsf(value);
#pragma unroll
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    const int q = peak == 0.f ? 0 : __float2int_rn(value * __fdividef(127.f, peak));
    dst.data[offset + i] = int8_t(q);
    if (!(i & 31)) dst.scale[(offset + i) / 32] = __float2half_rn(peak * (1.f / 127.f));
}

__device__ __forceinline__ int dot16(int4 a, int4 b) {
    return __dp4a(a.w, b.w, __dp4a(a.z, b.z, __dp4a(a.y, b.y, __dp4a(a.x, b.x, 0))));
}
__device__ __forceinline__ float reduce(float value) {
#pragma unroll
    for (int d = 16; d; d >>= 1) value += __shfl_down_sync(0xffffffff, value, d);
    return value;
}
// One warp per row, each lane reads half a group per iteration. Share
// weights across all short-prefix columns and fuse the gate/up projection.
template <int Width, int N, bool Gate = false> __global__ void gemv(Q8 w, Q8 x, float *y, bool add, Q8 up = {}) {
    static_assert(Width % 512 == 0);
    constexpr int packets = Width / 16;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    float sums[N]{};
    float upper = 0.f;
#pragma unroll 2
    for (int j = lane; j < packets; j += 32) {
        const int wr = row * packets + j;
        const int4 weight = reinterpret_cast<const int4 *>(w.data)[wr];
        const float ws = __half2float(w.scale[wr >> 1]);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const int ar = i * packets + j;
            const int4 act = reinterpret_cast<const int4 *>(x.data)[ar];
            const float xs = __half2float(x.scale[ar >> 1]);
            sums[i] += float(dot16(weight, act)) * (ws * xs);
            if constexpr (Gate) {
                const int4 u = reinterpret_cast<const int4 *>(up.data)[wr];
                upper += float(dot16(u, act)) * (__half2float(up.scale[wr >> 1]) * xs);
            }
        }
    }
    if constexpr (Gate) upper = reduce(upper);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        float sum = reduce(sums[i]);
        if (lane == 0) {
            const int idx = i * (gridDim.x * 4) + row;
            if constexpr (Gate)
                y[idx] = (sum / (1.f + __expf(-sum))) * upper;
            else
                y[idx] = add ? y[idx] + sum : sum;
        }
    }
}
__global__ void combine(const float *embedding, const float *hidden, float *out, int *position, int pos) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int j = (i / H) * (2 * H) + i % H;
    if (i == 0) *position = pos;
    out[j] = embedding[i];
    out[j + H] = hidden[i];
}
// Keep a second choice for ambiguous steps. Only the helper uses this
// logit gap. The target decides both the winning path and all emitted IDs.
__global__ void runner_up(const float *logits, int *ids) {
    __shared__ int winners[256];
    const int best = ids[0], lane = threadIdx.x;
    if (unsigned(best) >= V) return; // Host token lookup will reject an invalid argmax.
    int pick = lane == best ? lane + 256 : lane;
    float score = logits[pick];
#pragma unroll 5
    for (int j = lane + 256; j < V; j += 256) {
        const float value = logits[j];
        if (j != best && value > score) {
            pick = j;
            score = value;
        }
    }
    winners[lane] = pick;
    for (int step = 128; step; step >>= 1) {
        __syncthreads();
        if (lane < step) {
            const int other = winners[lane + step];
            if (logits[other] > logits[pick]) pick = other;
            winners[lane] = pick;
        }
    }
    if (!lane) {
        ids[1] = pick;
        ids[2] = __float_as_int(logits[best] - logits[pick]);
    }
}
} // namespace

struct Eagle::Impl {
    Storage mem;
    cudaStream_t s;
    const int base_capacity;
    void *base_cache;
    int capacity;
    std::vector<int> tokens;
    int8_t *arena;
    std::unique_ptr<int8_t[]> snapshot;
    bool lent = false;
    Q8 fc, q, k, v, o, gate, up, down, head;
    Q8 act;
    const float *in_norm, *hidden_norm, *post_norm, *final_norm;
    float *features, *emb, *states, *a, *b, *in, *query, *key, *value, *mix, *scores, *work, *rec;
    int *position, *ids;
    void *cache;
    int pending = -1, predicted = -1;
    int choice[3]{};

    Impl(const std::string &path, int ctx, int batch, cudaStream_t stream)
        : s(stream), base_capacity(ctx), capacity(ctx) {
        EagleWeights model(path);
        tokens = std::move(model.tokens);
        constexpr size_t chunk = 4 * 1024 * 1024;
        Storage scratch;
        auto *stage = scratch.allocate<BF>(chunk);
        arena = mem.allocate<int8_t>(packed_bytes);
        size_t used = 0;
        auto matrix = [&](const char *name, size_t count) {
            // Each 256 values consume 256 data bytes and 16 scale bytes.
            // Both arrays therefore retain int4 alignment without padding.
            if (count % 256 || used % alignof(int4) || q8_bytes(count) > packed_bytes - used)
                throw std::logic_error("Invalid EAGLE-3 matrix layout");
            Q8 packed_w{arena + used, reinterpret_cast<half *>(arena + used + count)};
            used += q8_bytes(count);
            const auto *src = model.get(name);
            for (size_t off = 0; off < count; off += chunk) {
                const size_t n = std::min(chunk, count - off);
                check(cudaMemcpyAsync(stage, src + off, n * sizeof(BF), cudaMemcpyHostToDevice, s));
                quantize<<<n / 256, 256, 0, s>>>(stage, packed_w, int(off));
            }
            return packed_w;
        };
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
        check(cudaStreamSynchronize(s));
        if (used != packed_bytes) throw std::logic_error("Unexpected EAGLE-3 arena size");
        in_norm = norm("midlayer.input_layernorm.weight");
        hidden_norm = norm("midlayer.hidden_norm.weight");
        post_norm = norm("midlayer.post_attention_layernorm.weight");
        final_norm = norm("norm.weight");
        features = mem.allocate<float>(batch * 3 * H);
        emb = mem.allocate<float>(batch * H);
        // Process the helper in short tiles even for large target batches.
        // The input capture above is the only scratch that scales with prefill.
        constexpr int tile = verify_max;
        states = mem.allocate<float>((tile + 1) * H);
        rec = mem.allocate<float>(H);
        a = mem.allocate<float>(std::max(tile * H, F));
        b = mem.allocate<float>(std::max(tile * H, F));
        in = mem.allocate<float>(tile * 2 * H);
        act = allocate_q8(mem, tile * 3 * H);
        query = mem.allocate<float>(Q);
        key = mem.allocate<float>(tile * K);
        value = mem.allocate<float>(tile * K);
        mix = mem.allocate<float>(Q);
        scores = mem.allocate<float>(V);
        // Only single-token predictions use query scratch. At batch one
        // its size is independent of the active cache capacity.
        work = mem.allocate<float>(attn_work_floats(ctx, 1));
        ids = mem.allocate<int>(257);
        position = mem.allocate<int>(1);
        base_cache = cache = mem.allocate<char>(kv_bytes(ctx, 16));
        check(cudaStreamSynchronize(s));
    }
    void prepare(const float *x, int width, int n) { quantize<<<n * width / 256, 256, 0, s>>>(x, act); }
    template <int Width> void mul(const Q8 &w, float *y, int rows, int n, bool add = false) {
        if (n == 1) return gemv<Width, 1><<<rows / 4, 128, 0, s>>>(w, act, y, add);
        if constexpr (Width == 3 * H || Width == 2 * H) {
            switch (n) {
            case 2:
                return gemv<Width, 2><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 3:
                return gemv<Width, 3><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 4:
                return gemv<Width, 4><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 5:
                return gemv<Width, 5><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 6:
                return gemv<Width, 6><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 7:
                return gemv<Width, 7><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            case 8:
                return gemv<Width, 8><<<rows / 4, 128, 0, s>>>(w, act, y, add);
            }
        }
        throw std::logic_error("Unexpected draft projection width");
    }
    void attend(int pos, const float *input, const float *state, int n, bool output) {
        rms(input, in_norm, a, n, H, s);
        rms(state, hidden_norm, b, n, H, s);
        combine<<<n * H / 256, 256, 0, s>>>(a, b, in, position, pos);
        prepare(in, 2 * H, n);
        if (output) mul<2 * H>(q, query, Q, n);
        mul<2 * H>(k, key, K, n);
        mul<2 * H>(v, value, K, n);
        eagle_attention(output ? query : nullptr, key, value, cache, capacity, position, work,
                        output ? mix : nullptr, n, s);
    }
    // Each EAGLE row pairs target features at t with the actual embedding at t+1.
    // Only materialize the kept prefix, after any rejected target rows have been discarded.
    void settle(int pos) {
        if (pending < 0) return;
        if (pos <= pending) throw std::logic_error("Missing target prefix");
        for (int offset = 0; offset < pos - pending; offset += verify_max) {
            const int start = pending + offset;
            const int n = std::min(verify_max, pos - start);
            prepare(features + offset * 3 * H, 3 * H, n);
            mul<3 * H>(fc, states + H, H, n);
            // A predicted anchor already has a valid cache row. Keep the final
            // real feature as the previous state for the next tile.
            const int skip = int(start == 0 || start == predicted);
            if (n > skip) attend(start + skip - 1, emb + (offset + skip) * H, states + skip * H, n - skip, false);
            check(cudaMemcpyAsync(states, states + n * H, H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        pending = -1;
    }
    int predict(int pos, int step, const float *embedding) {
        if (!step) {
            settle(pos);
            predicted = pos;
            check(cudaMemcpyAsync(rec, states, H * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        check(cudaMemcpyAsync(emb, embedding, H * sizeof(float), cudaMemcpyHostToDevice, s));
        attend(pos - 1 + step, emb, rec, 1, true);
        prepare(mix, Q, 1);
        mul<Q>(o, rec, H, 1, true);
        rms(rec, post_norm, in, 1, H, s);
        prepare(in, H, 1);
        gemv<H, 1, true><<<F / 4, 128, 0, s>>>(gate, act, a, false, up);
        prepare(a, F, 1);
        mul<F>(down, rec, H, 1, true);
        rms(rec, final_norm, in, 1, H, s);
        prepare(in, H, 1);
        mul<H>(head, scores, V, 1);
        greedy(scores, ids, 1, V, s);
        runner_up<<<1, 256, 0, s>>>(scores, ids);
        check(cudaMemcpyAsync(choice, ids, sizeof(choice), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        return tokens.at(choice[0]);
    }
};
Eagle::Eagle(const std::string &path, int context, int batch, cudaStream_t stream)
    : impl(std::make_unique<Impl>(path, context, batch, stream)) {}
Eagle::~Eagle() = default;
size_t Eagle::arena_bytes() const { return packed_bytes; }
void *Eagle::lend_arena() {
    // The matrices never change. Commit the host snapshot only after the
    // first transfer succeeds so a failed attempt can be retried safely.
    std::unique_ptr<int8_t[]> copy;
    if (!impl->snapshot) {
        copy = std::make_unique_for_overwrite<int8_t[]>(packed_bytes);
        check(cudaMemcpyAsync(copy.get(), impl->arena, packed_bytes, cudaMemcpyDeviceToHost, impl->s));
    }
    check(cudaStreamSynchronize(impl->s));
    if (copy) impl->snapshot = std::move(copy);
    impl->lent = true;
    return impl->arena;
}
void Eagle::restore_arena() {
    if (!impl->lent) return;
    check(cudaMemcpyAsync(impl->arena, impl->snapshot.get(), packed_bytes, cudaMemcpyHostToDevice, impl->s));
    check(cudaStreamSynchronize(impl->s));
    impl->lent = false;
}
void Eagle::reset(void *extended_cache, int extended_capacity) {
    if (extended_cache && (extended_capacity < impl->base_capacity || extended_capacity > 262144))
        throw std::invalid_argument("Invalid extended EAGLE-3 cache capacity");
    impl->cache = extended_cache ? extended_cache : impl->base_cache;
    impl->capacity = extended_cache ? extended_capacity : impl->base_capacity;
    impl->pending = impl->predicted = -1;
}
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
int Eagle::alternative() const { return impl->tokens.at(impl->choice[1]); }
float Eagle::gap() const { return std::bit_cast<float>(impl->choice[2]); }
void Eagle::promote(int row) {
    auto move = [&](float *base, int width) {
        check(cudaMemcpyAsync(base + row * width, base + (row + 1) * width, width * sizeof(float),
                              cudaMemcpyDeviceToDevice, impl->s));
    };
    move(impl->features, 3 * H);
    move(impl->emb, H);
}
int Eagle::predict(int pos, int step, const float *embedding) { return impl->predict(pos, step, embedding); }
} // namespace qvl
