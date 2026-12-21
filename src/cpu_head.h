#pragma once

#include <ggml.h>

namespace qvl {

// Host-side tail of the vocabulary projection. Both weight and logits point
// at the first spilled vocabulary row. The stride is in floats, not bytes.
void cpu_head(const void *weight, ggml_type type, int rows, int width, const float *x, int n, float *logits,
              int stride);

} // namespace qvl
