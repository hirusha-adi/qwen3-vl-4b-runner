#include "attention.h"
#include "pack_q8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <type_traits>
#include <stdexcept>

namespace qvl {
namespace {

constexpr int D = 128;
constexpr int Q = 32;
constexpr int KV = 8;
constexpr int Group = Q / KV;
constexpr int Width = D / 32; // channels per lane
constexpr int ScaleLanes = 32 / Width;
constexpr int Tile = 16;
constexpr int VerifyMax = 8;      // anchor plus up to seven proposed tokens
constexpr int PartStride = D + 8; // FP32 numerator, maximum, sum, alignment
constexpr float Eps = 1.0e-6f;
constexpr float Log2Scale = 1.4426950408889634f / 11.3137085f; // log2(e) / sqrt(D)
constexpr float EmptyMax = -1.0e30f;
constexpr unsigned All = 0xffffffffu;

struct alignas(8) Lane {
    half x[Width];
};

// Data planes are dense, followed by one FP16 scale per 32 elements in
// quantized modes. Each lane owns four contiguous channels.
template <int Bits> struct Cache {
    using Word = std::conditional_t<Bits == 4, unsigned short, unsigned>;
    unsigned char *base;
    int capacity;

    __device__ __forceinline__ int row(int head, int token, int plane) const {
        return (plane * KV + head) * capacity + token;
    }

    __device__ __forceinline__ half *scales() const {
        return reinterpret_cast<half *>(base + size_t(2 * KV * D * Bits / 8) * capacity);
    }

    __device__ __forceinline__ void put(int r, int lane, const float (&x)[Width]) const {
        const int i = 32 * r + lane;
        if constexpr (Bits == 16) {
            Lane v;
#pragma unroll
            for (int j = 0; j < Width; ++j) v.x[j] = __float2half_rn(x[j]);
            reinterpret_cast<Lane *>(base)[i] = v;
        } else {
            constexpr int Bias = 1 << (Bits - 1);
            constexpr int Peak = Bias - 1;
            float a = 0;
#pragma unroll
            for (int j = 0; j < Width; ++j) a = fmaxf(a, fabsf(x[j]));
#pragma unroll
            for (int d = 1; d < ScaleLanes; d *= 2) a = fmaxf(a, __shfl_xor_sync(All, a, d));
            const half s = __float2half_rn(fmaxf(a / Peak, 0x1p-24f));
            if (lane % ScaleLanes == 0) scales()[i / ScaleLanes] = s;
            const float inv = 1.0f / __half2float(s);
            Word packed = 0;
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                const int q = max(-Peak, min(Peak, __float2int_rn(x[j] * inv)));
                packed |= Word(q + Bias) << (Bits * j);
            }
            reinterpret_cast<Word *>(base)[i] = packed;
        }
    }

    __device__ __forceinline__ Lane get(int r, int lane) const {
        const int i = 32 * r + lane;
        if constexpr (Bits == 16) {
            return reinterpret_cast<const Lane *>(base)[i];
        } else {
            const Word p = reinterpret_cast<const Word *>(base)[i];
            const half s = scales()[i / ScaleLanes];
            Lane v;
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                const int q = int((p >> (Bits * j)) & ((1u << Bits) - 1)) - (1 << (Bits - 1));
                v.x[j] = __hmul(__int2half_rn(q), s);
            }
            return v;
        }
    }
};

__device__ __forceinline__ float warp_sum(float a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(All, a, d);
    return a;
}

// One warp per Q or K head. Rotate queries and keys at the same coordinates.
template <int Bits, bool Eagle, bool Sibling>
__global__ void prepare(const float *q, const float *k, const float *v, const float *qn, const float *kn,
                        Cache<Bits> cache, const int *pos, half *query, int rope_offset, const int *image_pos) {
    int lane = threadIdx.x;
    // Put KV heads first so a cache-only launch can omit the query blocks.
    int kv_h = blockIdx.x;
    int h = kv_h - KV;
    int t = blockIdx.y;
    int p = *pos + t;
    bool is_q = h >= 0;
    int ki = ((t * KV + kv_h) * D) + lane * Width;
    const float *src = is_q ? q + (t * Q + h) * D + lane * Width : k + ki;
    float x[Width], ss = 0;
#pragma unroll
    for (int j = 0; j < Width; ++j) {
        x[j] = src[j];
        if constexpr (!Eagle) ss += x[j] * x[j];
    }
    if constexpr (!Eagle) {
        const float *norm = (is_q ? qn : kn) + lane * Width;
        const float rms = rsqrtf(warp_sum(ss) / D + Eps);
#pragma unroll
        for (int j = 0; j < Width; ++j) x[j] *= rms * norm[j];
    }

    // Share two rotary frequencies per lane across 64 pairs. Each pair
    // spans opposite halves of the head, 16 lanes apart.
    constexpr int Pairs = D / 2;
    constexpr float Base = 5000000.0f;
    constexpr int Frequencies = Pairs / 32;
    float sn[Frequencies], cs[Frequencies];
#pragma unroll
    for (int i = 0; i < Frequencies; ++i) {
        const int pair = lane * Frequencies + i;
        int coord = p;
        if constexpr (!Eagle) {
            // Interleaved sections [24, 20, 20, 0]. With the pinned ggml
            // layout, pairs 61 and 62 use the zero fourth coordinate.
            coord = image_pos ? image_pos[3 * t + pair % 3] : p + rope_offset;
            if constexpr (Sibling) coord -= t + 1 == int(gridDim.y);
            if (pair == 61 || pair == 62) coord = 0;
        }
        float theta = powf(powf(Base, -1.0f / Pairs), float(pair));
        sincosf(float(coord) * theta, &sn[i], &cs[i]);
    }
#pragma unroll
    for (int j = 0; j < Width; ++j) {
        const int pair = (lane * Width + j) % Pairs;
        float c = __shfl_sync(All, cs[j % Frequencies], pair / Frequencies);
        float s = __shfl_sync(All, sn[j % Frequencies], pair / Frequencies);
        float y = __shfl_xor_sync(All, x[j], Pairs / Width);
        x[j] = x[j] * c + (lane < Pairs / Width ? -y : y) * s;
    }

    if (is_q) {
        Lane a;
#pragma unroll
        for (int j = 0; j < Width; ++j) a.x[j] = __float2half_rn(x[j]);
        reinterpret_cast<Lane *>(query)[(t * Q + h) * 32 + lane] = a;
    } else {
        cache.put(cache.row(kv_h, p, 0), lane, x);
#pragma unroll
        for (int j = 0; j < Width; ++j) x[j] = v[ki + j];
        cache.put(cache.row(kv_h, p, 1), lane, x);
    }
}

// Multiple independent online softmax reductions per key head. Keep the
// launch shape fixed through CUDA Graph replay and bound work by *pos.
constexpr int TokensPerPart = 8;
__device__ __forceinline__ int active_parts(int end, int parts, bool prefill) {
    return min(parts, prefill ? (end + 127) / 128 : (end + TokensPerPart - 1) / TokensPerPart);
}

// Every verification row must use the same reduction order as one-token
// decode. Only omit parts that can never be active within this context.
int verification_parts(int capacity) { return std::min(D, (capacity + TokensPerPart - 1) / TokensPerPart); }

template <int Bits, bool Sibling>
__global__ void decode(Cache<Bits> cache, const int *pos, const half *query, int parts, float *partial) {
    const int lane = threadIdx.x;
    const int part = blockIdx.x * blockDim.y + threadIdx.y;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    // The final sibling sees the same prefix as the previous row.
    // Substitute its own physical KV slot at the last logical index.
    const bool alternate = Sibling && t + 1 == int(gridDim.z);
    const int end = *pos + t + 1 - int(alternate);
    const int live = active_parts(end, parts, false);
    if (part >= live) return;
    const int first = t * Q + h * Group;
    float q[Group][Width], acc[Group][Width] = {}, m[Group], sum[Group] = {};
#pragma unroll
    for (int i = 0; i < Group; ++i) {
        m[i] = EmptyMax;
        Lane a = reinterpret_cast<const Lane *>(query)[(first + i) * 32 + lane];
#pragma unroll
        for (int j = 0; j < Width; ++j) q[i][j] = __half2float(a.x[j]);
    }
    for (int p = part; p < end; p += live) {
        const int slot = p + int(alternate && p + 1 == end);
        const Lane k = cache.get(cache.row(h, slot, 0), lane);
        const Lane v = cache.get(cache.row(h, slot, 1), lane);
// Reuse both dequantized vectors across the four grouped queries.
#pragma unroll
        for (int i = 0; i < Group; ++i) {
            float dot = 0;
#pragma unroll
            for (int j = 0; j < Width; ++j) dot += q[i][j] * __half2float(k.x[j]);
            float score = warp_sum(dot) * Log2Scale;
            float mx = fmaxf(m[i], score);
            const float old = exp2f(m[i] - mx), w = exp2f(score - mx);
            sum[i] = sum[i] * old + w;
            m[i] = mx;
#pragma unroll
            for (int j = 0; j < Width; ++j) acc[i][j] = acc[i][j] * old + w * __half2float(v.x[j]);
        }
    }
#pragma unroll
    for (int i = 0; i < Group; ++i) {
        // Compact FP32 numerator rows and contiguous (max, sum) pairs.
        float *head = partial + (first + i) * parts * PartStride;
        reinterpret_cast<float4 *>(head + part * D)[lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        if (lane == 0) reinterpret_cast<float2 *>(head + parts * D)[part] = make_float2(m[i], sum[i]);
    }
}

// MMA fragment layout: lane 4*r+c holds rows r,r+8 and columns 2*c,2*c+1.
// A pair of such fragments (16 columns) packs directly into the A operand
// for the next MMA after the row-wise softmax.
__device__ __forceinline__ void mma(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                    unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned pack(float a, float b) {
    return unsigned(__half_as_ushort(__float2half_rn(a))) | (unsigned(__half_as_ushort(__float2half_rn(b))) << 16);
}

// Each block processes 16 tokens and one group of four query heads. A KV
// tile is unpacked once into shared memory and read by all four warps.
// Scores and output accumulators are kept on-chip, independent of context.
template <int Bits>
__global__ void prefill(Cache<Bits> cache, const int *pos, const half *query, int n, int parts, float *partial) {
    constexpr int Pitch = D + 8; // rotate shared banks from one row to the next
    __shared__ __align__(16) half sk[Tile][Pitch];
    __shared__ __align__(16) half sv[Tile][Pitch];
    const int tile = blockIdx.z * Tile;
    const int begin = *pos + tile;
    const int end = *pos + min(tile + Tile, n);
    const int part = blockIdx.x;
    const int live = active_parts(end, parts, true);
    if (part >= live) return;

    const int lane = threadIdx.x;
    const int r = lane >> 2, c = (lane & 3) * 2;
    const int h = blockIdx.y, warp = threadIdx.y;
    const int qh = h * Group + warp;
    unsigned q[D / 16][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int t = min(tile + r + 8 * j, n - 1);
        const half *row = query + (t * Q + qh) * D + c;
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
            q[i][j] = *reinterpret_cast<const unsigned *>(row + i * 16);
            q[i][j + 2] = *reinterpret_cast<const unsigned *>(row + i * 16 + 8);
        }
    }
    float acc[D / 8][4] = {};
    float m[2] = {EmptyMax, EmptyMax}, sum[2] = {};
    for (int p = part * Tile; p < end; p += live * Tile) {
#pragma unroll 1
        for (int i = warp; i < Tile; i += Group) {
            Lane k = {}, v = {};
            if (p + i < end) {
                k = cache.get(cache.row(h, p + i, 0), lane);
                v = cache.get(cache.row(h, p + i, 1), lane);
            }
            reinterpret_cast<Lane *>(sk[i])[lane] = k;
            reinterpret_cast<Lane *>(sv[i])[lane] = v;
        }
        __syncthreads();
        float s[2][4] = {};
#pragma unroll
        for (int i = 0; i < D / 16; ++i) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const half *key = sk[r + 8 * j] + 16 * i + c;
                mma(s[j], q[i][0], q[i][1], q[i][2], q[i][3], *reinterpret_cast<const unsigned *>(key),
                    *reinterpret_cast<const unsigned *>(key + 8));
            }
        }
        float old[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int last = begin + r + j * 8;
            float mx = m[j];
#pragma unroll
            for (int z = 0; z < 2; ++z) {
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    float &a = s[z][2 * j + x];
                    a = p + 8 * z + c + x <= last ? a * Log2Scale : -CUDART_INF_F;
                    mx = fmaxf(mx, a);
                }
            }
            mx = fmaxf(mx, __shfl_xor_sync(All, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(All, mx, 2));
            old[j] = exp2f(m[j] - mx);
            m[j] = mx;
            float den = 0;
#pragma unroll
            for (int z = 0; z < 2; ++z) {
#pragma unroll
                for (int x = 0; x < 2; ++x) {
                    float &a = s[z][2 * j + x];
                    a = exp2f(a - mx);
                    den += a;
                }
            }
            den += __shfl_xor_sync(All, den, 1);
            den += __shfl_xor_sync(All, den, 2);
            sum[j] = sum[j] * old[j] + den;
        }
        const unsigned a0 = pack(s[0][0], s[0][1]), a1 = pack(s[0][2], s[0][3]);
        const unsigned a2 = pack(s[1][0], s[1][1]), a3 = pack(s[1][2], s[1][3]);
#pragma unroll
        for (int i = 0; i < D / 8; ++i) {
            unsigned v0, v1;
            unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(sv[lane & 15] + i * 8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr)
                         : "memory");
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] *= old[j / 2];
            mma(acc[i], a0, a1, a2, a3, v0, v1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = tile + r + 8 * j;
        if (t < n) {
            float *dst = partial + ((t * Q + qh) * parts + part) * PartStride;
#pragma unroll
            for (int i = 0; i < D / 8; ++i) {
                dst[i * 8 + c] = acc[i][2 * j];
                dst[i * 8 + c + 1] = acc[i][2 * j + 1];
            }
            if (c == 0) {
                dst[D] = m[j];
                dst[D + 1] = sum[j];
            }
        }
    }
}

template <bool Decode, bool Sibling>
__global__ void finish(const int *pos, const float *partial, int n, int parts, float *out, block_q8_1 *packed) {
    constexpr int Warps = D / 32;
    __shared__ float coeff[D];
    __shared__ float tmp[Warps];
    int h = blockIdx.x, d = threadIdx.x, t = h / Q;
    const int end = *pos + (n >= Tile ? min((t / Tile + 1) * Tile, n) : t + 1) - int(Sibling && t + 1 == n);
    int live = active_parts(end, parts, n >= Tile);
    const float *src = partial + h * parts * PartStride;
    constexpr int Pitch = Decode ? D : PartStride;
    const float2 *stats = reinterpret_cast<const float2 *>(src + parts * D);
    float y;
    if (live == 1) {
        y = src[d] / (Decode ? stats[0].y : src[D + 1]);
    } else {
        float2 ms = make_float2(EmptyMax, 0.f);
        if (d < live) ms = Decode ? stats[d] : make_float2(src[d * PartStride + D], src[d * PartStride + D + 1]);
        float m = ms.x;
        float mx = m;
#pragma unroll
        for (int i = 16; i; i /= 2) mx = fmaxf(mx, __shfl_xor_sync(All, mx, i));
        if ((d & 31) == 0) tmp[d / 32] = mx;
        __syncthreads();
        mx = tmp[d % Warps];
#pragma unroll
        for (int i = Warps / 2; i; i /= 2) mx = fmaxf(mx, __shfl_xor_sync(All, mx, i));
        __syncthreads();
        const float w = exp2f(m - mx);
        coeff[d] = w;
        float z = ms.y * w;
        z = warp_sum(z);
        if ((d & 31) == 0) tmp[d / 32] = z;
        __syncthreads();
        z = warp_sum(d % 32 < Warps ? tmp[d % Warps] : 0);
        float a = 0;
        int i = 0;
        if constexpr (Decode) {
            for (; i + 16 <= live; i += 16) {
#pragma unroll
                for (int j = 0; j < 16; ++j) a += coeff[i + j] * src[(i + j) * Pitch + d];
            }
        }
        for (; i < live; ++i) a += coeff[i] * src[i * Pitch + d];
        y = a / z;
    }
    if (packed)
        store_q8(y, packed, h * D + d);
    else
        out[h * D + d] = y;
}

template <int Bits, bool Eagle = false, bool Sibling = false>
void run(const float *q, const float *k, const float *v, const float *qn, const float *kn, void *base, int capacity,
         const int *pos, float *work, float *out, int n, cudaStream_t stream, int rope_offset, const int *image_pos,
         block_q8_1 *packed = nullptr) {
    Cache<Bits> cache{static_cast<unsigned char *>(base), capacity};
    auto *query = reinterpret_cast<half *>(work);
    const int heads = q ? KV + Q : KV;
    prepare<Bits, Eagle, Sibling>
        <<<dim3(heads, n), 32, 0, stream>>>(q, k, v, qn, kn, cache, pos, query, rope_offset, image_pos);
    if (!q) return;
    auto *partial = work + n * Q * D / 2;
    int parts;
    if (n < Tile) {
        parts = n > 1 && n <= VerifyMax ? verification_parts(capacity) : D / n;
        decode<Bits, Sibling>
            <<<dim3((parts + 3) / 4, KV, n), dim3(32, 4), 0, stream>>>(cache, pos, query, parts, partial);
    } else {
        const int tiles = (n + Tile - 1) / Tile;
        parts = tiles >= 32 ? 1 : 32 / tiles;
        prefill<<<dim3(parts, KV, tiles), dim3(32, Group), 0, stream>>>(cache, pos, query, n, parts, partial);
    }
    if (n < Tile)
        finish<true, Sibling><<<Q * n, D, 0, stream>>>(pos, partial, n, parts, out, packed);
    else
        finish<false, false><<<Q * n, D, 0, stream>>>(pos, partial, n, parts, out, packed);
}

struct TargetCaches {
    static constexpr int layers = 36;
    Lane *base[layers];
};

__global__ void copy_kv_kernel(TargetCaches caches, int capacity, int dst, int src) {
    // Each warp transfers one complete 128-channel key or value.
    const int plane = blockIdx.y * blockDim.y + threadIdx.y;
    Lane *head = caches.base[blockIdx.x] + plane * capacity * 32;
    head[dst * 32 + threadIdx.x] = head[src * 32 + threadIdx.x];
}

__global__ void write_kv_rows_kernel(Lane *dst, const Lane *src, int capacity, const int *pos) {
    // Each warp writes one 256-byte row. Read the offset at graph replay.
    const int row = blockIdx.y * capacity + *pos + blockIdx.x;
    const int index = row * 32 + threadIdx.x;
    dst[index] = src[index];
}

} // namespace

void copy_kv(void *const *caches, int capacity, int dst, int src, cudaStream_t stream) {
    TargetCaches table;
    for (int i = 0; i < TargetCaches::layers; ++i) table.base[i] = static_cast<Lane *>(caches[i]);
    copy_kv_kernel<<<dim3(TargetCaches::layers, 2 * KV / 4), dim3(32, 4), 0, stream>>>(table, capacity, dst, src);
}

void write_kv_rows(void *dst, const void *src, int capacity, const int *pos, int n, cudaStream_t stream) {
    write_kv_rows_kernel<<<dim3(n, 2 * KV), 32, 0, stream>>>(static_cast<Lane *>(dst),
                                                             static_cast<const Lane *>(src), capacity, pos);
}

size_t kv_bytes(int capacity, int bits) {
    return size_t(capacity) * KV * 2 * (D * bits / 8 + (bits == 16 ? 0 : (D / 32) * sizeof(half)));
}

size_t attn_work_floats(int capacity, int batch) {
    // Upper bound on n * parts for every n <= batch, including short tails.
    const int verify = std::min(batch, VerifyMax) * verification_parts(capacity);
    const int rows = std::max(verify, batch < Tile ? D : std::max(512, batch));
    return size_t(batch) * Q * D / 2 + size_t(rows) * Q * PartStride;
}

void attention(const float *q, const float *k, const float *v, const float *qn, const float *kn, void *cache,
               int capacity, int bits, const int *pos, float *work, float *out, int n, cudaStream_t stream,
               int rope_offset, const int *image_pos, bool sibling) {
    if (n == 0) return;
    if (sibling) {
        if (n < 3 || n > VerifyMax || bits != 16 || image_pos)
            throw std::invalid_argument("Invalid sibling verification chunk");
        run<16, false, true>(q, k, v, qn, kn, cache, capacity, pos, work, out, n, stream, rope_offset, nullptr);
    } else if (bits == 16)
        run<16>(q, k, v, qn, kn, cache, capacity, pos, work, out, n, stream, rope_offset, image_pos);
    else if (bits == 8)
        run<8>(q, k, v, qn, kn, cache, capacity, pos, work, out, n, stream, rope_offset, image_pos);
    else
        run<4>(q, k, v, qn, kn, cache, capacity, pos, work, out, n, stream, rope_offset, image_pos);
}

void attention_packed(const float *q, const float *k, const float *v, const float *qn, const float *kn, void *cache,
                      int capacity, const int *pos, float *work, void *packed, int n, cudaStream_t stream,
                      int rope_offset, const int *image_pos, bool sibling) {
    auto *dst = static_cast<block_q8_1 *>(packed);
    if (sibling) {
        if (n < 3 || n > VerifyMax || image_pos) throw std::invalid_argument("Invalid sibling verification chunk");
        run<16, false, true>(q, k, v, qn, kn, cache, capacity, pos, work, nullptr, n, stream, rope_offset, nullptr,
                             dst);
    } else
        run<16>(q, k, v, qn, kn, cache, capacity, pos, work, nullptr, n, stream, rope_offset, image_pos, dst);
}

void eagle_attention(const float *q, const float *k, const float *v, void *cache, int capacity, const int *pos,
                     float *work, float *out, int n, cudaStream_t stream) {
    if (n == 0) return;
    run<16, true>(q, k, v, nullptr, nullptr, cache, capacity, pos, work, out, n, stream, 0, nullptr);
}

} // namespace qvl
