#include "../src/attention.h"
#include "../src/projection.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
constexpr int N = 512, H = 32, K = 8, D = 128, Width = H * D, KVWidth = K * D;
using Position = std::array<int, 3>;

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> struct Buffer {
    T *p;
    explicit Buffer(size_t n) { check(cudaMallocManaged(&p, n * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
};

float fp16(float x) { return __half2float(__float2half_rn(x)); }

// Scalar CPU reference. Reconstruct the model's RMSNorm and rotary
// pairs in double precision, independently of the warp distribution.
void rotate(const float *x, const float *weight, Position pos, float *y) {
    double s = 0;
    for (int i = 0; i < D; ++i) s += double(x[i]) * x[i];
    const double inv = 1 / std::sqrt(s / D + 1e-6);
    for (int i = 0; i < D; ++i) y[i] = float(x[i] * inv * weight[i]);
    constexpr int pairs = D / 2;
    for (int i = 0; i < pairs; ++i) {
        constexpr int sections[] = {24, 20, 20};
        const int axis = i % 3;
        const int coord = i / 3 < sections[axis] ? pos[axis] : 0;
        double angle = coord * std::pow(5.e6, -double(i) / pairs);
        float a = y[i], b = y[i + pairs];
        y[i] = float(a * std::cos(angle) - b * std::sin(angle));
        y[i + pairs] = float(b * std::cos(angle) + a * std::sin(angle));
    }
}

void quantize(float *x, int bits) {
    if (bits == 16) {
        for (int i = 0; i < D; ++i) x[i] = fp16(x[i]);
        return;
    }
    constexpr int group = 32;
    const int peak = (1 << (bits - 1)) - 1;
    for (int start = 0; start < D; start += group) {
        float m = 0;
        for (int i = start; i < start + group; ++i) m = std::max(m, std::abs(x[i]));
        float scale = fp16(std::max(m / peak, 0x1p-24f));
        for (int i = start; i < start + group; ++i) x[i] = fp16(scale * std::nearbyint(x[i] / scale));
    }
}

struct Inputs {
    Buffer<float> q{N * Width}, k{N * KVWidth}, v{N * KVWidth}, qn{D}, kn{D};
    Buffer<int> pos{N};
    Inputs() {
        std::mt19937 rng(2026);
        auto fill = [&](float *p, int count, float base, float spread) {
            std::uniform_real_distribution<float> dist(base - spread, base + spread);
            for (int i = 0; i < count; ++i) p[i] = dist(rng);
        };
        fill(q.p, N * Width, 0, 1);
        fill(k.p, N * KVWidth, 0, 1);
        fill(v.p, N * KVWidth, 0, 1);
        fill(qn.p, D, 1, 0.3f);
        fill(kn.p, D, 1, 0.3f);
        std::fill_n(v.p, 32, 0.0f);
        std::fill_n(k.p + KVWidth, D, 0.0f);
        std::iota(pos.p, pos.p + N, 0);
    }
};

// For long contexts only row zero and the tail are populated. Each
// intervening zero key contributes exp(0) to the softmax denominator.
double reference_error(const Inputs &x, int bits, const float *out, int rows = N, int gap = 0,
                       const Position *positions = nullptr) {
    auto pos = [=](int t) {
        const int p = t ? t + gap : 0;
        return positions ? positions[t] : Position{p, p, p};
    };
    std::vector<float> k(rows * K * D), v(x.v.p, x.v.p + rows * K * D);
    for (int i = 0; i < rows * K; ++i) {
        rotate(x.k.p + i * D, x.kn.p, pos(i / K), k.data() + i * D);
        quantize(k.data() + i * D, bits);
        quantize(v.data() + i * D, bits);
    }
    double error = 0;
    // Exercise both sides of the tile and split boundaries, plus the end.
    for (int t : {0, 1, 7, 8, 15, 16, 17, 31, 32, 48, 63, 127, 128, 240, 255, 256, 510, 511}) {
        if (t >= rows) break;
        for (int h = 0; h < H; ++h) {
            const int row = (t * H + h) * D;
            const int group = h / (H / K);
            float q[D];
            rotate(x.q.p + row, x.qn.p, pos(t), q);
            quantize(q, 16);
            double logits[N], sum = 0, result[D] = {};
            for (int i = 0; i <= t; ++i) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += double(q[d]) * k[(i * K + group) * D + d];
                logits[i] = s / std::sqrt(double(D));
            }
            double maxlogit = *std::max_element(logits, logits + t + 1);
            if (t && gap) {
                maxlogit = std::max(0.0, maxlogit);
                sum = gap * std::exp(-maxlogit);
            }
            for (int i = 0; i <= t; ++i) {
                double w = std::exp(logits[i] - maxlogit);
                sum += w;
                for (int d = 0; d < D; ++d) result[d] += w * v[(i * K + group) * D + d];
            }
            for (int d = 0; d < D; ++d) {
                double ref = result[d] / sum;
                error = std::max(error, std::abs(ref - out[row + d]));
            }
        }
    }
    return error;
}

bool test(const Inputs &x, int bits) {
    // Deliberately use a non-power-of-two cache capacity.
    constexpr int cap = N + 3;
    Buffer<unsigned char> cache(qvl::kv_bytes(cap, bits));
    Buffer<float> work(qvl::attn_work_floats(cap, N)), out(N * Width);
    std::vector<float> baseline;
    double worst_ref = 0, worst_pair = 0;
    auto run = [&](std::vector<int> chunks) {
        check(cudaMemset(cache.p, 0xff, qvl::kv_bytes(cap, bits)));
        check(cudaMemset(out.p, 0xff, N * Width * sizeof(float)));
        int t = 0;
        for (int count : chunks) {
            qvl::attention(x.q.p + t * Width, x.k.p + t * KVWidth, x.v.p + t * KVWidth, x.qn.p, x.kn.p, cache.p,
                           cap, bits, x.pos.p + t, work.p, out.p + t * Width, count, nullptr);
            t += count;
        }
        if (t != N) std::abort();
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        if (baseline.empty()) baseline.assign(out.p, out.p + N * Width);
        for (int i = 0; i < N * Width; ++i) {
            if (!std::isfinite(out.p[i])) {
                std::fprintf(stderr, "Non-finite output at token %d, channel %d\n", i / Width, i % Width);
                std::exit(1);
            }
            worst_pair = std::max(worst_pair, std::abs(double(out.p[i]) - baseline[i]));
        }
        worst_ref = std::max(worst_ref, reference_error(x, bits, out.p));
    };
    run({N});
    run({1, 8, 15, 16, 17, 31, 41, 126, 257});
    run(std::vector<int>(N, 1));
    std::printf("KV %2d-bit: max absolute CPU error %.7g, chunk error %.7g\n", bits, worst_ref, worst_pair);
    return worst_ref < 0.002 && worst_pair < 0.001;
}

// Compare every Q8_1 code, scale and sum with the original per-row packer.
bool packed_parity(const Inputs &x, const float *sequential, void *cache, int cap, const int *pos, float *work,
                   int n, int offset, bool sibling) {
    constexpr int row = Width / 32 * 36, guard = 128;
    const int bytes = n * row;
    Buffer<unsigned char> expected(bytes), packed(bytes + 2 * guard);
    check(cudaMemset(expected.p, 0x5a, bytes));
    check(cudaMemset(packed.p, 0xa5, bytes + 2 * guard));
    qvl::Projection proj{};
    for (int i = 0; i < n; ++i) {
        proj.quant = expected.p + i * row;
        proj.prepare(sequential + i * Width, Width, 1);
    }
    qvl::attention_packed(x.q.p, x.k.p, x.v.p, x.qn.p, x.kn.p, cache, cap, pos, work, packed.p + guard, n, nullptr,
                          offset, nullptr, sibling);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < guard; ++i) {
        if (packed.p[i] != 0xa5 || packed.p[guard + bytes + i] != 0xa5) {
            std::fprintf(stderr, "Packed attention guard failure at %d, n=%d, sibling=%d\n", *pos, n, sibling);
            return false;
        }
    }
    if (std::memcmp(expected.p, packed.p + guard, bytes)) {
        std::fprintf(stderr, "Packed attention differs at %d, n=%d, sibling=%d\n", *pos, n, sibling);
        return false;
    }
    return true;
}

// Match successive greedy steps bit for bit, including windows crossing
// a softmax split and windows beyond the 128-part limit.
bool verify_parity(const Inputs &x, int start) {
    constexpr int bits = 16, window = 8;
    const int cap = start + window;
    Buffer<int> pos(cap);
    std::iota(pos.p, pos.p + cap, 0);
    Buffer<unsigned char> cache(qvl::kv_bytes(cap, bits));
    Buffer<float> work(qvl::attn_work_floats(cap, window));
    Buffer<float> results(window * window * Width);
    check(cudaMemset(cache.p, 0xff, qvl::kv_bytes(cap, bits)));
    for (int t = 0; t < start; t += N) {
        qvl::attention(nullptr, x.k.p, x.v.p, nullptr, x.kn.p, cache.p, cap, bits, pos.p + t, nullptr, nullptr,
                       std::min(N, start - t), nullptr);
    }
    auto run = [&](int i, int count, float *out) {
        qvl::attention(x.q.p + i * Width, x.k.p + i * KVWidth, x.v.p + i * KVWidth, x.qn.p, x.kn.p, cache.p, cap,
                       bits, pos.p + start + i, work.p, out, count, nullptr, start >= 18 ? -18 : 0);
    };
    for (int i = 0; i < window; ++i) run(i, 1, results.p + i * Width);
    for (int n = 2; n <= window; ++n) run(0, n, results.p + (n - 1) * window * Width);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int n = 2; n <= window; ++n) {
        if (std::memcmp(results.p, results.p + (n - 1) * window * Width, n * Width * sizeof(float))) {
            std::fprintf(stderr, "Verification differs from sequential decode at position %d, n=%d\n", start, n);
            return false;
        }
    }
    for (int n = 1; n <= window; ++n) {
        if (!packed_parity(x, results.p, cache.p, cap, pos.p + start, work.p, n, start >= 18 ? -18 : 0, false))
            return false;
    }
    return true;
}

// Both children must match a single-token decode from the same parent.
// Their logical positions coincide but their physical KV slots must differ.
bool sibling_parity(const Inputs &x, int start, int n, int offset) {
    constexpr int guard = 128;
    const int cap = start + n;
    const size_t bytes = qvl::kv_bytes(cap, 16), row = D * sizeof(half);
    const size_t scratch = qvl::attn_work_floats(cap, n);
    Buffer<int> pos(cap);
    std::iota(pos.p, pos.p + cap, 0);
    Buffer<unsigned char> ref(bytes + 2 * guard), tree(bytes + 2 * guard);
    Buffer<float> work(scratch + 2 * guard), out(n * Width + 2 * guard), expected(n * Width);
    std::fill_n(work.p, scratch + 2 * guard, -77.f);
    std::fill_n(out.p, n * Width + 2 * guard, -77.f);
    check(cudaMemset(ref.p, 0xa5, bytes + 2 * guard));
    for (int t = 0; t < start; t += N) {
        qvl::attention(nullptr, x.k.p, x.v.p, nullptr, x.kn.p, ref.p + guard, cap, 16, pos.p + t, nullptr, nullptr,
                       std::min(N, start - t), nullptr);
    }
    check(cudaMemcpyAsync(tree.p, ref.p, bytes + 2 * guard, cudaMemcpyDeviceToDevice));
    auto single = [&](int i, int p) {
        qvl::attention(x.q.p + i * Width, x.k.p + i * KVWidth, x.v.p + i * KVWidth, x.qn.p, x.kn.p, ref.p + guard,
                       cap, 16, pos.p + p, work.p + guard, expected.p + i * Width, 1, nullptr, offset);
    };
    for (int i = 0; i < n - 1; ++i) single(i, start + i);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    std::vector<unsigned char> cache(ref.p, ref.p + bytes + 2 * guard);
    single(n - 1, cap - 2); // Overwrite the first child, reusing only the common prefix.
    qvl::attention(x.q.p, x.k.p, x.v.p, x.qn.p, x.kn.p, tree.p + guard, cap, 16, pos.p + start, work.p + guard,
                   out.p + guard, n, nullptr, offset, nullptr, true);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int plane = 0; plane < 2 * K; ++plane) {
        const size_t dst = guard + (plane * cap + cap - 1) * row;
        std::memcpy(cache.data() + dst, ref.p + dst - row, row);
    }
    for (int i = 0; i < guard; ++i) {
        if (tree.p[i] != 0xa5 || tree.p[guard + bytes + i] != 0xa5 || out.p[i] != -77.f ||
            out.p[guard + n * Width + i] != -77.f || work.p[i] != -77.f || work.p[guard + scratch + i] != -77.f) {
            std::fprintf(stderr, "Sibling attention guard failure at %d, n=%d\n", start, n);
            return false;
        }
    }
    if (std::memcmp(cache.data(), tree.p, cache.size()) ||
        std::memcmp(expected.p, out.p + guard, n * Width * sizeof(float))) {
        std::fprintf(stderr, "Sibling KV or output differs from sequential decode at %d, n=%d\n", start, n);
        return false;
    }
    // Poison the candidate rows so the packed path must write both children again.
    for (int plane = 0; plane < 2 * K; ++plane)
        check(cudaMemset(tree.p + guard + (plane * cap + start) * row, 0xff, n * row));
    if (!packed_parity(x, expected.p, tree.p + guard, cap, pos.p + start, work.p + guard, n, offset, true))
        return false;
    if (std::memcmp(cache.data(), tree.p, cache.size())) {
        std::fprintf(stderr, "Packed sibling KV differs at %d, n=%d\n", start, n);
        return false;
    }
    return true;
}

bool copy_kv_parity() {
    constexpr int layers = 36, cap = 11, dst = cap - 2, src = cap - 1, guard = 128;
    const size_t stride = qvl::kv_bytes(cap, 16) + 2 * guard, row = D * sizeof(half);
    Buffer<unsigned char> storage(layers * stride);
    std::vector<unsigned char> expected(layers * stride);
    std::mt19937 rng(314);
    for (auto &byte : expected) byte = static_cast<unsigned char>(rng());
    std::memcpy(storage.p, expected.data(), expected.size());
    std::array<void *, layers> caches;
    for (int i = 0; i < layers; ++i) {
        const size_t start = i * stride + guard;
        caches[i] = storage.p + start;
        for (int plane = 0; plane < 2 * K; ++plane) {
            auto *head = expected.data() + start + plane * cap * row;
            std::memcpy(head + dst * row, head + src * row, row);
        }
    }
    qvl::copy_kv(caches.data(), cap, dst, src, nullptr);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    // Compare every channel, untouched row and guard region in every layer.
    if (std::memcmp(storage.p, expected.data(), expected.size())) {
        std::fprintf(stderr, "Sibling KV promotion changed unexpected bytes\n");
        return false;
    }
    return true;
}

bool write_kv_rows_parity() {
    constexpr int cap = 13, n = 3, guard = 128;
    const size_t bytes = qvl::kv_bytes(cap, 16), row = D * sizeof(half);
    std::vector<unsigned char> source(bytes), expected(bytes + 2 * guard);
    std::mt19937 rng(735);
    for (auto &byte : source) byte = static_cast<unsigned char>(rng());
    unsigned char *src, *host, *dst;
    int *pos;
    check(cudaMalloc(&src, bytes));
    check(cudaMalloc(&pos, sizeof(int)));
    check(cudaHostAlloc(&host, expected.size(), cudaHostAllocMapped));
    check(cudaHostGetDevicePointer(&dst, host, 0));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    qvl::write_kv_rows(dst + guard, src, cap, pos, n, stream);
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    check(cudaGraphDestroy(graph));
    check(cudaMemcpyAsync(src, source.data(), bytes, cudaMemcpyHostToDevice, stream));
    bool ok = true;
    for (int start : {2, cap - n}) {
        // Replay at a different device position and compare all 16 planes,
        // untouched rows and both guards after each launch.
        std::memset(host, 0xa5, expected.size());
        std::fill(expected.begin(), expected.end(), 0xa5);
        for (int plane = 0; plane < 2 * K; ++plane) {
            const size_t offset = (plane * cap + start) * row;
            std::memcpy(expected.data() + guard + offset, source.data() + offset, n * row);
        }
        check(cudaMemcpyAsync(pos, &start, sizeof(int), cudaMemcpyHostToDevice, stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        if (std::memcmp(host, expected.data(), expected.size())) {
            std::fprintf(stderr, "KV writeback differs at position %d\n", start);
            ok = false;
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaStreamDestroy(stream));
    check(cudaFreeHost(host));
    check(cudaFree(pos));
    check(cudaFree(src));
    return ok;
}

// A rectangular image spans two chunks. Text resumes at the longest
// image dimension while the cache continues past every image token.
bool image_context(const Inputs &x, int bits) {
    constexpr int prefix = 7, height = 4, width = 6, patches = height * width;
    constexpr int suffix = prefix + patches, rows = suffix + 18, offset = width - patches;
    Buffer<unsigned char> cache(qvl::kv_bytes(rows, bits));
    Buffer<float> work(qvl::attn_work_floats(rows, rows)), out(rows * Width);
    Buffer<int> image_pos(3 * patches);
    Position positions[rows];
    for (int t = 0; t < rows; ++t) {
        if (t >= prefix && t < suffix) {
            const int i = t - prefix;
            positions[t] = {prefix, prefix + i / width, prefix + i % width};
            std::copy_n(positions[t].data(), 3, image_pos.p + 3 * i);
        } else {
            positions[t].fill(t < prefix ? t : t + offset);
        }
    }
    auto run = [&](int t, int n, int shift, const int *coords = nullptr) {
        qvl::attention(x.q.p + t * Width, x.k.p + t * KVWidth, x.v.p + t * KVWidth, x.qn.p, x.kn.p, cache.p, rows,
                       bits, x.pos.p + t, work.p, out.p + t * Width, n, nullptr, shift, coords);
    };
    check(cudaMemset(cache.p, 0xff, qvl::kv_bytes(rows, bits)));
    run(0, prefix, 0);
    run(prefix, 1, 0, image_pos.p);
    run(prefix + 1, patches - 1, 0, image_pos.p + 3);
    run(suffix, rows - suffix - 1, offset);
    run(rows - 1, 1, offset);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < rows * Width; ++i)
        if (!std::isfinite(out.p[i])) return false;
    const double error = reference_error(x, bits, out.p, rows, 0, positions);
    std::printf("KV %2d-bit: interleaved image/text CPU error %.7g\n", bits, error);

    // Rebuild the prefix without computing any queries. Decoding the last
    // token must give the same output, including after the position shift.
    float *last = out.p + (rows - 1) * Width;
    std::vector<float> expected(last, last + Width);
    check(cudaMemset(cache.p, 0xff, qvl::kv_bytes(rows, bits)));
    check(cudaMemset(last, 0xff, Width * sizeof(float)));
    auto cache_only = [&](int t, int n, int shift, const int *coords = nullptr) {
        qvl::attention(nullptr, x.k.p + t * KVWidth, x.v.p + t * KVWidth, nullptr, x.kn.p, cache.p, rows, bits,
                       x.pos.p + t, nullptr, nullptr, n, nullptr, shift, coords);
    };
    cache_only(0, prefix, 0);
    cache_only(prefix, patches, 0, image_pos.p);
    cache_only(suffix, rows - suffix - 1, offset);
    run(rows - 1, 1, offset);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    if (!std::equal(expected.begin(), expected.end(), last)) {
        std::fprintf(stderr, "KV %d-bit cache-only prefix changed the last token\n", bits);
        return false;
    }
    return error < 0.002;
}

// Relative positions as large as the full model limit, without spending
// quadratic time prefilling the empty middle or allocating full prompt inputs.
bool long_context(const Inputs &x, int bits, int cap) {
    constexpr int tail = 16, rows = tail + 1, guard = 128;
    const size_t bytes = qvl::kv_bytes(cap, bits);
    if (bits == 16) {
        size_t free_bytes, total;
        check(cudaMemGetInfo(&free_bytes, &total));
        if (free_bytes < bytes + (64u << 20)) {
            std::printf("Skipping FP16 at %d tokens due to available memory\n", cap);
            return true;
        }
    }
    Buffer<unsigned char> storage(bytes + 2 * guard);
    auto *cache = storage.p + guard;
    Buffer<float> work(qvl::attn_work_floats(cap, tail)), out((rows + 1) * Width);
    Buffer<int> pos(3);
    pos.p[0] = 0;
    pos.p[1] = cap - tail;
    pos.p[2] = cap - 1;
    check(cudaMemset(storage.p, 0xa5, guard));
    check(cudaMemset(cache, 0, bytes));
    check(cudaMemset(cache + bytes, 0xa5, guard));
    check(cudaMemset(out.p, 0xff, (rows + 1) * Width * sizeof(float)));
    auto run = [&](int input, int position, int count, int output) {
        qvl::attention(x.q.p + input * Width, x.k.p + input * KVWidth, x.v.p + input * KVWidth, x.qn.p, x.kn.p,
                       cache, cap, bits, pos.p + position, work.p, out.p + output * Width, count, nullptr);
    };
    run(0, 0, 1, 0);
    run(1, 1, tail, 1);
    run(tail, 2, 1, rows); // Recompute the last row with the decode kernel.
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    for (int i = 0; i < guard; ++i) {
        if (storage.p[i] != 0xa5 || cache[bytes + i] != 0xa5) {
            std::fprintf(stderr, "KV %d-bit cache bounds failure at %d tokens\n", bits, cap);
            return false;
        }
    }
    for (int i = 0; i < (rows + 1) * Width; ++i) {
        if (!std::isfinite(out.p[i])) {
            std::fprintf(stderr, "KV %d-bit non-finite result at %d tokens, index %d\n", bits, cap, i);
            return false;
        }
    }
    const double cpu = reference_error(x, bits, out.p, rows, cap - rows);
    float pair = 0;
    for (int i = 0; i < Width; ++i)
        pair = std::max(pair, std::abs(out.p[tail * Width + i] - out.p[rows * Width + i]));
    std::printf("KV %2d-bit, %6d tokens: CPU error %.7g, prefill/decode error %.7g\n", bits, cap, cpu, pair);
    // Large absolute angles round differently between FP32 and FP64 RoPE.
    // Near a quantization boundary that can also move a key by one bin.
    return cpu < (bits == 4 ? 0.008 : 0.002) && pair < 0.001;
}

} // namespace

int main() {
    std::printf("Attention with %d heads of width %d\n", H, D);
    Inputs inputs;
    bool ok = true;
    for (int start : {0, 7, 127, 255, 511, 1023, 4096}) ok &= verify_parity(inputs, start);
    // End exactly on a split, straddle it, then exercise the 128-part cap.
    ok &= sibling_parity(inputs, 6, 3, 0);
    ok &= sibling_parity(inputs, 7, 3, 0);
    for (int n = 3; n <= 8; ++n) ok &= sibling_parity(inputs, 121, n, -18);
    ok &= sibling_parity(inputs, 1023, 3, -18);
    ok &= copy_kv_parity();
    ok &= write_kv_rows_parity();
    for (int bits : {16, 8, 4}) {
        ok &= test(inputs, bits);
        ok &= image_context(inputs, bits);
    }

    // Correlate queries with the local keys and give the final token a
    // matching distant key. Both should remain visible among 262K zero keys.
    std::fill_n(inputs.qn.p, D, 0.8f);
    std::fill_n(inputs.kn.p, D, 0.8f);
    std::copy_n(inputs.k.p + 16 * K * D, K * D, inputs.k.p);
    for (int t = 0; t <= 16; ++t)
        for (int h = 0; h < H; ++h)
            std::copy_n(inputs.k.p + (t * K + h / (H / K)) * D, D, inputs.q.p + (t * H + h) * D);
    for (int bits : {16, 8, 4})
        for (int cap : {2048, 2049, 32768, 65536}) ok &= long_context(inputs, bits, cap);
    ok &= long_context(inputs, 4, 262144);
    return ok ? 0 : 1;
}
