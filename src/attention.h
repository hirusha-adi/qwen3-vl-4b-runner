#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace qvl {

// Cache is per full-attention layer. One scratch allocation can serve all layers.
size_t kv_bytes(int capacity, int bits);
size_t attn_work_floats(int capacity, int batch);

// Enqueue a causal chunk at *pos. All buffers, including pos, are on device.
// The caller validates 0 <= *pos <= capacity - n and bits in {4,8,16}.
// Qwen3-VL: q[n][32][128], k/v[n][8][128], qn/kn[128], out[n][32][128].
// Text uses *pos + t + rope_offset. An image chunk supplies absolute
// image_pos[n][3] coordinates (time, row, column) instead. Cache indices
// and causal masking normally use *pos + t. In FP16 verification with
// sibling=true (3 to 8 rows), the final two rows have the same parent.
// They share one RoPE position, each attending only to its own branch.
// Pass null q and out together to populate only the KV cache. In that
// case qn and work are unused and may also be null.
// Verification chunks of up to eight rows use the single-token softmax
// reduction order, including when a chunk crosses a partition boundary.
void attention(const float *q, const float *k, const float *v, const float *qn, const float *kn, void *cache,
               int capacity, int bits, const int *pos, float *work, float *out, int n, cudaStream_t stream,
               int rope_offset = 0, const int *image_pos = nullptr, bool sibling = false);

// FP16 target attention that writes Q8_1 projection inputs directly.
// Requires a query and 1 to 8 rows, including sibling verification windows.
void attention_packed(const float *q, const float *k, const float *v, const float *qn, const float *kn, void *cache,
                      int capacity, const int *pos, float *work, void *packed, int n, cudaStream_t stream,
                      int rope_offset, const int *image_pos, bool sibling = false);

// Copy one FP16 cache row in all 36 target layers. The host array
// holds device-accessible cache pointers and is consumed synchronously.
void copy_kv(void *const *caches, int capacity, int dst, int src, cudaStream_t stream);

// Write n new FP16 rows from a staging cache to mapped memory. Both
// caches have the same capacity. The device position may change on replay.
void write_kv_rows(void *dst, const void *src, int capacity, const int *pos, int n, cudaStream_t stream);

// EAGLE-3 uses unnormalized Q/K, text RoPE for all pairs and its own FP16
// cache. The same null q/out convention supports a cache-only prefix.
void eagle_attention(const float *q, const float *k, const float *v, void *cache, int capacity, const int *pos,
                     float *work, float *out, int n, cudaStream_t stream);

} // namespace qvl
