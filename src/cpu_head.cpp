#include "cpu_head.h"

#include <ggml-cpu.h>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace qvl {

void cpu_head(const void *weight, ggml_type type, int rows, int width, const float *x, int n, float *logits,
              int stride) {
    if (!rows || !n) return;
    if (rows < 0 || width != 2560 || n < 0 || stride < rows ||
        (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K)) {
        throw std::invalid_argument("Invalid CPU output projection dimensions or weight type");
    }
    static const auto quantize = [] {
        ggml_cpu_init();
        return ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    }();
    const auto *traits = ggml_get_type_traits_cpu(type);
    const auto dot = traits->vec_dot;
    if (!dot || !quantize || traits->vec_dot_type != GGML_TYPE_Q8_K)
        throw std::runtime_error("Missing ggml CPU K-quant dot product");

    // Quantize once per input token and reuse the same storage on subsequent
    // decode steps. Share the caller's buffer with the OpenMP workers.
    const size_t input_bytes = ggml_row_size(GGML_TYPE_Q8_K, width);
    const size_t weight_bytes = ggml_row_size(type, width);
    thread_local std::vector<std::byte> scratch;
    if (scratch.size() < input_bytes * n) scratch.resize(input_bytes * n);
    auto *inputs = scratch.data();
    for (int t = 0; t < n; ++t) quantize(x + size_t(t) * width, inputs + t * input_bytes, width);

// A worker streams a contiguous section of the head, reusing each
// weight row across all tokens of a speculative verification batch.
#pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < rows; ++r) {
        const auto *w = static_cast<const std::byte *>(weight) + r * weight_bytes;
        for (int t = 0; t < n; ++t)
            dot(width, logits + size_t(t) * stride + r, 0, w, 0, inputs + t * input_bytes, 0, 1);
    }
}

} // namespace qvl
