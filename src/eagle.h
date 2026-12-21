#pragma once
#include <cuda_runtime_api.h>
#include <cstddef>
#include <memory>
#include <string>

namespace qvl {

// A proposal-only, single-layer EAGLE-3 model. Only the target emits tokens.
class Eagle {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Eagle(const std::string &path, int context, int batch, cudaStream_t stream);
    ~Eagle();
    // Lend the packed matrices between requests. The engine must stop
    // using this region and restore it before running the helper again.
    size_t arena_bytes() const;
    void *lend_arena();
    void restore_arena();
    // Begin a new request. The caller owns any extended FP16 cache and
    // keeps it alive until the stream finishes. Null restores the original.
    void reset(void *extended_cache = nullptr, int extended_capacity = 0);
    void begin(int pos);
    void capture(int layer, const float *x, int n);
    // Keep the alternate row when the verifier selects the runner-up.
    void promote(int row);
    int alternative() const;
    float gap() const;
    int predict(int pos, int step, const float *embedding);
};
} // namespace qvl
