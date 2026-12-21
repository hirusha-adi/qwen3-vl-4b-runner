#include "../src/projection.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using namespace qvl;
constexpr int rows = 128;

template <class T> struct Buffer {
    T *p;
    explicit Buffer(size_t count) { check(cudaMallocManaged(&p, count * sizeof(T))); }
    Buffer(const Buffer &) = delete;
    ~Buffer() { cudaFree(p); }
};

void test(int k, ggml_type type) {
    std::mt19937 rng(k);
    const size_t bytes = rows * ggml_row_size(type, k);
    Buffer<unsigned char> weights(2 * bytes), quant(3 * verify_max * k);
    std::vector<float> w(2 * rows * k);
    std::normal_distribution<float> dist(0, 1 / std::sqrt(float(k)));
    for (float &v : w) v = dist(rng);
    if (ggml_quantize_chunk(type, w.data(), weights.p, 0, 2 * rows, k, nullptr) != 2 * bytes)
        throw std::runtime_error("Weight quantization failed");
    const Matrix gate{weights.p, type, rows, k}, up{weights.p + bytes, type, rows, k};
    Buffer<float> x(verify_max * k);
    std::uniform_real_distribution<float> input(-1.5f, 1.5f);
    for (int i = 0; i < verify_max * k; ++i) x.p[i] = input(rng);
    std::fill_n(x.p, 32, 0.f);
    std::fill_n(x.p + k, 32, 1.5f);

    Projection p{};
    p.quant = quant.p;
    // Independent CPU reference with the same per-warp Q8 scales as the GPU.
    ggml_get_type_traits(type)->to_float(weights.p, w.data(), w.size());
    std::vector<float> xq(verify_max * k), g(verify_max * rows), u(verify_max * rows);
    for (int i = 0; i < verify_max * k; i += 32) {
        float max_abs = 0;
        for (int j = 0; j < 32; ++j) max_abs = std::max(max_abs, std::abs(x.p[i + j]));
        if (max_abs == 0.f) continue;
        float scale = max_abs / 127.f;
        float rounded = ggml_fp16_to_fp32(ggml_fp32_to_fp16(scale));
        for (int j = 0; j < 32; ++j) xq[i + j] = std::round(x.p[i + j] / scale) * rounded;
    }
    for (int t = 0; t < verify_max; ++t) {
        for (int r = 0; r < rows * 2; ++r) {
            double sum = 0;
            for (int j = 0; j < k; ++j) sum += double(xq[t * k + j]) * w[r * k + j];
            (r < rows ? g : u)[t * rows + r % rows] = float(sum);
        }
    }
    Buffer<float> y(verify_max * (rows + 17));
    const bool swiglu = k == 2560 && type == GGML_TYPE_Q4_K;
    for (int mode = 0; mode < (swiglu ? 3 : 2); ++mode) {
        const bool fused = mode == 2, add = mode == 1;
        const int stride = fused ? rows : rows + 17;
        constexpr float initial = 0.375f;
        float max_error = 0;
        for (int n = 1; n <= verify_max; ++n) {
            std::fill_n(y.p, verify_max * stride, initial);
            p.prepare(x.p, k, n);
            if (fused)
                p.ffn(gate, up, y.p, nullptr, n);
            else
                p.run(gate, y.p, n, add, stride);
            check(cudaGetLastError());
            check(cudaDeviceSynchronize());
            for (int t = 0; t < verify_max; ++t) {
                for (int r = 0; r < stride; ++r) {
                    const int i = t * rows + r;
                    const bool written = t < n && r < rows;
                    float expected = initial;
                    if (written) {
                        const float v = g[i];
                        expected = fused ? v / (1 + std::exp(-v)) * u[i] : v + (add ? initial : 0);
                    }
                    const float actual = y.p[t * stride + r];
                    const float err = std::abs(actual - expected);
                    // The packed path groups partial sums differently.
                    if (!(err <= (written ? 1e-5f * (1 + std::abs(expected)) : 0.f))) {
                        std::fprintf(stderr, "k=%d mode=%d n=%d t=%d row=%d got %.9g expected %.9g\n", k, mode, n,
                                     t, r, actual, expected);
                        std::exit(1);
                    }
                    max_error = std::max(max_error, err);
                }
            }
        }
        std::printf("%s k=%d %s n=1..8 max abs error %.3g\n", ggml_type_name(type), k,
                    fused ? "SwiGLU"
                    : add ? "residual"
                          : "GEMV",
                    max_error);
    }
}

void test_norm(int width) {
    constexpr int n = 3;
    Buffer<float> x(n * width), scale(width), out(n * width);
    for (int i = 0; i < width; ++i) scale.p[i] = 1.f + 0.1f * (i % 9);
    for (int i = 0; i < n * width; ++i) x.p[i] = float(i / width) * ((i % 19) - 9);
    rms(x.p, scale.p, out.p, n, width, nullptr);
    check(cudaDeviceSynchronize());
    for (int t = 0; t < n; ++t) {
        const auto *row = x.p + t * width;
        double sum = 0;
        for (int j = 0; j < width; ++j) sum += row[j] * row[j];
        double inv = 1.0 / std::sqrt(sum / width + 1.e-6);
        for (int j = 0; j < width; ++j) {
            double expected = row[j] * inv * scale.p[j];
            if (!(std::abs(out.p[t * width + j] - expected) <= 1.e-6))
                throw std::runtime_error("RMS norm mismatch");
        }
    }
}

void test_norm_prepare() {
    constexpr int width = 2560, batch = verify_max + 1;
    Buffer<float> x(batch * width), scale(width), norm(batch * width);
    Buffer<unsigned char> expected(3 * batch * width), actual(3 * batch * width);
    Projection p{};
    std::mt19937 rng(35);
    std::normal_distribution<float> dist;
    for (int iter = 0; iter < 16; ++iter) {
        for (int i = 0; i < width; ++i) scale.p[i] = dist(rng);
        for (int i = 0; i < batch * width; ++i) x.p[i] = iter ? dist(rng) : 0.f;
        std::fill_n(x.p, 32, 0.f);
        for (int n : {1, 3, verify_max, batch}) {
            // Each Q8_1 block has two half values and 32 signed bytes.
            // Short batches also store Q4_K packets. Longer ones use FP16.
            int bytes = n * width * 2;
            if (n <= verify_max) {
                bytes = n * width / 32 * 36;
                if (n > 1) bytes += n * (width + width / 2);
            }
            std::fill_n(expected.p, bytes, 0x5a);
            std::fill_n(actual.p, bytes, 0xa5);
            p.quant = expected.p;
            rms(x.p, scale.p, norm.p, n, width, p.stream);
            p.prepare(norm.p, width, n);
            p.quant = actual.p;
            p.norm_prepare(x.p, scale.p, n <= verify_max ? nullptr : norm.p, n);
            check(cudaDeviceSynchronize());
            if (!std::equal(expected.p, expected.p + bytes, actual.p))
                throw std::runtime_error("Fused RMS normalization changed packed bytes");
        }
    }
}

void test_greedy(int vocab) {
    constexpr int n = 2;
    Buffer<float> logits(n * vocab);
    Buffer<int> ids(n * 257);
    std::fill_n(logits.p, n * vocab, -1.f);
    logits.p[vocab - 1] = 1.f;
    logits.p[vocab + 7] = logits.p[2 * vocab - 1] = 2.f;
    greedy(logits.p, ids.p, n, vocab, nullptr);
    check(cudaDeviceSynchronize());
    if (ids.p[0] != vocab - 1 || ids.p[1] != 7) throw std::runtime_error("Greedy token mismatch");
}
} // namespace

int main() {
    test(2560, GGML_TYPE_Q4_K);
    test(4096, GGML_TYPE_Q4_K);
    test(9728, GGML_TYPE_Q4_K);
    test(2560, GGML_TYPE_Q6_K);
    test(9728, GGML_TYPE_Q6_K);
    test_norm(2560);
    test_norm_prepare();
    test_greedy(151936);
}
