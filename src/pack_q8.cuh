#pragma once
#include <ggml-cuda/vecdotq.cuh>

namespace qvl {

__device__ __forceinline__ void store_q8(float val, block_q8_1 *y, int i) {
    const float max_abs = warp_reduce_max<32>(fabsf(val));
    const float scale = max_abs / 127.f;
    const int q = max_abs == 0.f ? 0 : int(roundf(val / scale));
    const int sum = warp_reduce_sum<32, true>(q);
    y[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) y[i / 32].ds = make_half2(scale, scale * sum);
}

} // namespace qvl
