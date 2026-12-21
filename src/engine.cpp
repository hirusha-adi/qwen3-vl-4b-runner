#include "engine.h"
#include "eagle.h"
#include "vision.h"
#include "projection.h"
#include "attention.h"
#include <ggml-cpp.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <cstdio>

namespace qvl {
namespace {
constexpr size_t MiB = 1 << 20;
constexpr int attention_width = 4096, kv_width = 1024;
constexpr int blocks = 36, hidden = 2560, ff = 9728, vocab_size = 151936, head_dim = 128;

// Pinned pages cannot be swapped. Leave space for the host as well.
void check_host_memory(size_t bytes) {
#ifdef __linux__
    std::ifstream info("/proc/meminfo");
    std::string key, unit;
    size_t kib;
    while (info >> key >> kib >> unit) {
        if (key == "MemAvailable:") {
            if (kib * 1024 < bytes + 2048 * MiB)
                throw std::runtime_error("Too little available system RAM for offload");
            break;
        }
    }
#endif
}
size_t available_vram() {
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    return free;
}
struct Page {
    Matrix matrix;
    bool host;
    const void *cached = nullptr;
};

struct Layer {
    const float *pre, *post, *qn, *kn;
    Matrix q, k, v, proj, gate, up, down;
    Matrix streamed;
    const void *cached_tail = nullptr;
    size_t copy_bytes;
    void *cache;
    bool host_cache = false;
};

// Keep all addresses stable for the lifetime of captured CUDA graphs.
struct Resources {
    cudaStream_t stream = nullptr;
    cudaStream_t copies = nullptr, kv_copies = nullptr;
    cudaEvent_t kv_free = nullptr, kv_ready = nullptr;
    void init_kv_copies() {
        if (!kv_copies) check(cudaStreamCreateWithFlags(&kv_copies, cudaStreamNonBlocking));
        if (!kv_free) check(cudaEventCreateWithFlags(&kv_free, cudaEventDisableTiming));
        if (!kv_ready) check(cudaEventCreateWithFlags(&kv_ready, cudaEventDisableTiming));
    }
    std::array<cudaEvent_t, blocks + 1> consumed{};
    std::array<cudaEvent_t, blocks> ready{};
    cublasHandle_t blas = nullptr;
    std::array<cudaGraphExec_t, 2 * (verify_max + 1)> graphs{};
    std::vector<void *> device, host;
    Resources() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Resources() {
        cudaStreamSynchronize(stream);
        for (auto graph : graphs)
            if (graph) cudaGraphExecDestroy(graph);
        if (copies) {
            cudaStreamSynchronize(copies);
            cudaStreamDestroy(copies);
            for (auto event : ready)
                if (event) cudaEventDestroy(event);
            for (auto event : consumed)
                if (event) cudaEventDestroy(event);
        }
        if (kv_copies) {
            cudaStreamSynchronize(kv_copies);
            cudaStreamDestroy(kv_copies);
        }
        if (kv_free) cudaEventDestroy(kv_free);
        if (kv_ready) cudaEventDestroy(kv_ready);
        if (blas) cublasDestroy(blas);
        for (auto p : device) cudaFree(p);
        for (auto p : host) cudaFreeHost(p);
        cudaStreamDestroy(stream);
    }
    void clear_graphs() {
        for (auto &g : graphs) {
            if (g) check(cudaGraphExecDestroy(g));
            g = nullptr;
        }
    }
    void release(const void *p, bool cpu) {
        auto &pool = cpu ? host : device;
        auto it = std::find(pool.begin(), pool.end(), p);
        if (it == pool.end()) throw std::logic_error("Missing allocation");
        check(cpu ? cudaFreeHost(*it) : cudaFree(*it));
        pool.erase(it);
    }
    void *try_device(size_t bytes) {
        void *p = nullptr;
        auto status = cudaMalloc(&p, bytes);
        if (status == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        check(status);
        device.push_back(p);
        return p;
    }
    void *alloc(size_t bytes, bool cpu = false) {
        void *p = nullptr;
        if (cpu && bytes >= MiB) check_host_memory(bytes);
        if (cpu)
            check(cudaHostAlloc(&p, bytes, cudaHostAllocMapped));
        else
            check(cudaMalloc(&p, bytes));
        (cpu ? host : device).push_back(p);
        return p;
    }
};

struct Reader {
    std::ifstream file;
    gguf_context_ptr ctx;
    explicit Reader(const std::string &path)
        : file(path, std::ios::binary), ctx(gguf_init_from_file(path.c_str(), {true, nullptr})) {
        if (!file || !ctx) throw std::runtime_error("Cannot read GGUF: " + path);
        const auto arch_id = gguf_find_key(ctx.get(), "general.architecture");
        if (arch_id < 0 || gguf_get_kv_type(ctx.get(), arch_id) != GGUF_TYPE_STRING)
            throw std::runtime_error("Missing model architecture");
        const std::string arch = gguf_get_val_str(ctx.get(), arch_id);
        if (arch != "qwen3vl") throw std::runtime_error("Expected a Qwen3-VL GGUF");
        auto require = [&](const char *name, double value) {
            const auto key = arch + "." + name;
            auto i = gguf_find_key(ctx.get(), key.c_str());
            double val = -1;
            if (i >= 0 && gguf_get_kv_type(ctx.get(), i) == GGUF_TYPE_UINT32) val = gguf_get_val_u32(ctx.get(), i);
            if (i >= 0 && gguf_get_kv_type(ctx.get(), i) == GGUF_TYPE_FLOAT32) val = gguf_get_val_f32(ctx.get(), i);
            if (val != value) throw std::runtime_error(std::string("Unsupported model metadata: ") + key);
        };
        require("block_count", blocks);
        require("embedding_length", hidden);
        require("feed_forward_length", ff);
        require("attention.head_count", attention_width / head_dim);
        require("attention.head_count_kv", kv_width / head_dim);
        require("attention.key_length", head_dim);
        require("attention.value_length", head_dim);
        require("rope.freq_base", 5000000);
        constexpr int32_t sections[] = {24, 20, 20, 0};
        const auto rope = gguf_find_key(ctx.get(), "qwen3vl.rope.dimension_sections");
        if (rope < 0 || gguf_get_kv_type(ctx.get(), rope) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(ctx.get(), rope) != GGUF_TYPE_INT32 || gguf_get_arr_n(ctx.get(), rope) != 4 ||
            std::memcmp(gguf_get_arr_data(ctx.get(), rope), sections, sizeof(sections)) != 0)
            throw std::runtime_error("Unsupported Qwen3-VL rotary dimension sections");
        require("attention.layer_norm_rms_epsilon", 1e-6f);
        require("n_deepstack_layers", 3);
        if (gguf_find_key(ctx.get(), "qvl.pack.level") >= 0)
            throw std::runtime_error("Lossy qvl repack rejected. Use the original Unsloth GGUF.");
    }
    ggml_type select(const std::string &name, int rows, int width, bool matrix) {
        auto i = gguf_find_tensor(ctx.get(), name.c_str());
        if (i < 0) throw std::runtime_error("Missing tensor: " + name);
        auto shape = gguf_get_tensor_ne(ctx.get(), i);
        auto t = gguf_get_tensor_type(ctx.get(), i);
        bool valid =
            matrix ? (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K) : t == GGML_TYPE_F32;
        if (shape[0] != width || shape[1] != rows || shape[2] != 1 || shape[3] != 1 || !valid)
            throw std::runtime_error("Unsupported tensor type or shape: " + name);
        file.seekg(gguf_get_data_offset(ctx.get()) + gguf_get_tensor_offset(ctx.get(), i));
        return t;
    }
    void read(void *out, size_t bytes) {
        if (!file.read(static_cast<char *>(out), bytes)) throw std::runtime_error("Truncated GGUF data");
    }
};
} // namespace

struct Engine::Impl {
    Config cfg;
    std::unique_ptr<Eagle> eagle, parked;
    Resources res;
    cudaStream_t s = res.stream;
    int pos = 0, saved = -1, output_rows = 0;
    bool forked = false;
    int rope_offset = 0, graph_offset = 0;
    int *image_pos = nullptr;
    float *features = nullptr;
    Projection mat{};
    std::array<Layer, blocks> layers{};
    const int initial_context;
    int gpu_caches = blocks;
    int base_gpu_layers = 0;
    char *base_gpu = nullptr, *base_ram = nullptr;
    char *extra_gpu = nullptr, *extra_ram = nullptr;
    void *helper_cache = nullptr;
    bool helper_host = false;
    std::array<int, blocks> host_layers{};
    int graph_rows = 0;
    char *cache_stage = nullptr;
    std::vector<char> embeddings;
    ggml_type emb_type;
    const float *final_norm;
    std::vector<Page> head;
    size_t reserve = 0;
    int next_check = 0;
    void *buffers[2]{};
    float *x, *norm, *a, *b, *c, *mix, *work, *logits;
    float *emb_cpu;
    int *dev_pos, *dev_ids, *ids_cpu;
    size_t spilled = 0, resident = 0;

    Impl(const std::string &path, Config config) : cfg(config), initial_context(cfg.context) {
        if (cfg.batch < 1 || cfg.batch > 512 || cfg.context < 1 || cfg.context > cfg.context_limit ||
            cfg.context_limit > 262144 || cfg.reserve < 0 || cfg.draft < 0 || cfg.draft >= verify_max ||
            cfg.batch <= cfg.draft)
            throw std::invalid_argument("Invalid engine configuration");
        // Leave additional room for lazy CUDA module and graph allocations.
        reserve = (size_t(cfg.reserve) + 64) * MiB;
        if (available_vram() < reserve + 128 * MiB)
            throw std::runtime_error("Insufficient VRAM for CUDA state and desktop reserve");
        Reader f(path);
        if (!cfg.eagle.empty()) eagle = std::make_unique<Eagle>(cfg.eagle, cfg.context, cfg.batch, s);
        emb_type = f.select("token_embd.weight", vocab_size, hidden, true);
        check_host_memory(ggml_row_size(emb_type, hidden) * vocab_size + 64 * MiB);
        const int batch = cfg.batch;
        const int rows = cfg.draft ? cfg.draft + 1 : 1;
        mat.stream = s;
        if (batch > verify_max) {
            check(cublasCreate(&res.blas));
            check(cublasSetStream(res.blas, s));
            mat.blas = res.blas;
            mat.tile_bytes = 24 * MiB;
            mat.tile = res.alloc(mat.tile_bytes);
        }
        mat.quant = res.alloc(2 * batch * ff);
        auto floats = [this](size_t n) { return (float *)res.alloc(n * 4); };
        if (cfg.image) {
            features = floats(3 * batch * hidden);
            image_pos = (int *)res.alloc(3 * batch * sizeof(int));
        }
        x = floats(batch * hidden);
        norm = floats(batch * hidden);
        mix = floats(batch * attention_width);
        a = floats(batch * ff);
        b = floats(batch * ff);
        c = floats(batch * kv_width);
        // Host-backed vocabulary rows also use this buffer, even for tiny contexts.
        const size_t stage_bytes = 1024 * ggml_row_size(GGML_TYPE_Q6_K, hidden);
        // Split attention reaches its maximum scratch requirement at 1,024 rows.
        work = floats(std::max(attn_work_floats(cfg.context_limit, batch), stage_bytes / sizeof(float)));
        logits = floats(vocab_size * rows);
        dev_pos = (int *)res.alloc(4);
        dev_ids = (int *)res.alloc(rows * 257 * 4);
        ids_cpu = (int *)res.alloc(rows * 4, true);
        emb_cpu = (float *)res.alloc(4 * batch * hidden, true);
        size_t cache_size = kv_bytes(cfg.context, cfg.kv);
        // If the cache alone spills, the output pages will already be in
        // RAM. Leave the desktop a similar margin to those reclaimable pages.
        const size_t free_before_cache = available_vram();
        if (free_before_cache < reserve + blocks * cache_size + 64 * MiB && free_before_cache > reserve + 512 * MiB)
            reserve += 320 * MiB;
        // Very large contexts can also spill complete attention layers.
        void *caches = nullptr;
        for (; gpu_caches > 0; --gpu_caches) {
            if (available_vram() < reserve + cache_size * gpu_caches + 64 * MiB) continue;
            if ((caches = res.try_device(cache_size * gpu_caches))) break;
        }
        base_gpu = static_cast<char *>(caches);
        base_gpu_layers = gpu_caches;
        const int stage_slots = gpu_caches > 0 && gpu_caches < blocks && batch > verify_max;
        if (gpu_caches < blocks)
            base_ram = static_cast<char *>(res.alloc(cache_size * (blocks - gpu_caches + stage_slots), true));
        restore_cache();
        embeddings.resize(ggml_row_size(emb_type, hidden) * vocab_size);
        f.read(embeddings.data(), embeddings.size());

        // The 4B model ties its output projection to the input embeddings.
        const bool tied = gguf_find_tensor(f.ctx.get(), "output.weight") < 0;
        const char *head_name = tied ? "token_embd.weight" : "output.weight";
        const auto head_type = f.select(head_name, vocab_size, hidden, true);
        const size_t head_size = vocab_size * ggml_row_size(head_type, hidden);
        // Avoid per-tensor CUDA allocation granularity (hundreds of small tensors).
        // Keep FP32 constants on the GPU even if the matrices have to spill.
        size_t total_weights = tied ? head_size : 0, fixed = 0;
        for (int i = 0; i < gguf_get_n_tensors(f.ctx.get()); ++i) {
            if (std::strcmp(gguf_get_tensor_name(f.ctx.get(), i), "token_embd.weight") == 0) continue;
            size_t size = gguf_get_tensor_size(f.ctx.get(), i);
            total_weights += size;
            if (gguf_get_tensor_type(f.ctx.get(), i) == GGML_TYPE_F32) fixed += size;
        }
        size_t limit = total_weights, arena_size = 0, deficit = 0, saving = 0;
        char *arena = nullptr;
        // The output projection is allocated separately so it can shrink
        // while generation is live. Retry a smaller arena on fragmentation.
        // A Q6_K row at width 9728 is 7980 bytes. Split on 32 rows to keep
        // both halves 128-byte aligned, with a nonempty resident portion.
        constexpr int split = 32;
        const size_t alignment = split * ggml_row_size(GGML_TYPE_Q6_K, ff);
        const size_t max_streamed = (blocks - 2) * (hidden - split) * ggml_row_size(GGML_TYPE_Q4_K, ff);
        while (!arena) {
            size_t free = available_vram();
            limit = std::min(limit, free > reserve ? free - reserve : 0);
            deficit = total_weights - limit;
            const size_t base = total_weights - head_size;
            saving = std::min({deficit, 720 * MiB, base, max_streamed});
            arena_size = std::min(limit, base - saving + (deficit ? 2 * alignment + 256 : 0));
            if (!fixed || arena_size < fixed) throw std::runtime_error("No VRAM left for model constants");
            arena = static_cast<char *>(res.try_device(arena_size));
            if (!arena) limit = limit > 64 * MiB ? limit - 64 * MiB : 0;
        }
        size_t budget = arena_size - fixed;
        // Spread the deficit over all down projections, reserving two tiles
        // to prefetch the next layer while the GPU runs the current one.
        const size_t tile = (saving + blocks - 3) / (blocks - 2);
        if (tile && budget > 2 * (tile + alignment)) {
            const size_t bytes = (tile + alignment + 127) / 128 * 128;
            buffers[0] = arena;
            buffers[1] = arena + bytes;
            arena += 2 * bytes;
            arena_size -= 2 * bytes;
            budget -= 2 * bytes;
            check(cudaStreamCreateWithFlags(&res.copies, cudaStreamNonBlocking));
            for (auto &event : res.consumed) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            for (auto &event : res.ready) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
        // For larger shortages fall back to mapped host weights, head first.
        std::vector<char> staging(32 * MiB);
        auto read_device = [&](void *dst, size_t size) {
            for (size_t off = 0; off < size; off += staging.size()) {
                size_t chunk = std::min(size - off, staging.size());
                f.read(staging.data(), chunk);
                check(cudaMemcpy((char *)dst + off, staging.data(), chunk, cudaMemcpyHostToDevice));
            }
        };
        auto load = [&](size_t size, bool cpu, bool constant = false) -> void * {
            if (size % 128 || (!cpu && size > arena_size - resident))
                throw std::runtime_error("Unexpected weight alignment or size");
            void *dst = cpu ? res.alloc(size, true) : arena + resident;
            if (cpu) {
                spilled += size;
                f.read(dst, size);
            } else {
                if (!constant) budget -= size;
                resident += size;
                read_device(dst, size);
            }
            return dst;
        };
        std::string prefix;
        auto fp = [&](const char *name, int width, int r = 1) {
            f.select(prefix + name, r, width, false);
            return (const float *)load(r * width * 4, false, true);
        };
        auto weight = [&](const char *name, int nr, int width = hidden) -> Matrix {
            auto t = f.select(prefix + name, nr, width, true);
            size_t bytes = ggml_row_size(t, width) * nr;
            return {load(bytes, bytes > budget), t, nr, width};
        };
        final_norm = fp("output_norm.weight", hidden);
        for (int i = 0; i < blocks; i++) {
            Layer &l = layers[i];
            prefix = "blk." + std::to_string(i) + ".";
            l.pre = fp("attn_norm.weight", hidden);
            l.post = fp("ffn_norm.weight", hidden);
            l.q = weight("attn_q.weight", attention_width);
            l.k = weight("attn_k.weight", kv_width);
            l.v = weight("attn_v.weight", kv_width);
            l.qn = fp("attn_q_norm.weight", head_dim);
            l.kn = fp("attn_k_norm.weight", head_dim);
            l.proj = weight("attn_output.weight", hidden, attention_width);
            l.gate = weight("ffn_gate.weight", ff);
            l.up = weight("ffn_up.weight", ff);
            if (res.copies) {
                auto t = f.select(prefix + "ffn_down.weight", hidden, ff, true);
                size_t stride = ggml_row_size(t, ff);
                int rows = int((tile + split * stride - 1) / (split * stride)) * split;
                const size_t gpu_bytes = (hidden - rows) * stride;
                l.down = {load(gpu_bytes, gpu_bytes > budget), t, hidden - rows, ff};
                l.copy_bytes = rows * stride;
                l.streamed = {load(l.copy_bytes, true), t, rows, ff};
            } else
                l.down = weight("ffn_down.weight", hidden, ff);
        }
        f.select(head_name, vocab_size, hidden, true);
        // Re-read free VRAM after the disk reads. Other applications can
        // open or release allocations while we are loading the model.
        const size_t stride = ggml_row_size(head_type, hidden);
        for (int row = 0; row < vocab_size;) {
            const int rows = std::min(16384, vocab_size - row);
            const size_t bytes = stride * rows;
            void *dst = available_vram() >= reserve + bytes ? res.try_device(bytes) : nullptr;
            const bool host = !dst;
            if (host) {
                dst = res.alloc(bytes, true);
                f.read(dst, bytes);
                spilled += bytes;
            } else {
                read_device(dst, bytes);
                resident += bytes;
            }
            head.push_back({{dst, head_type, rows, hidden}, host});
            row += rows;
        }
        check(cudaDeviceSynchronize());
        rebalance();
        std::fprintf(stderr,
                     "Qwen3-VL-4B weights GPU %.1f MiB, mapped %.1f MiB, CPU embeddings %.1f MiB, KV %.1f MiB "
                     "(%d/%d on GPU), "
                     "free %.1f MiB, reserve %d MiB\n",
                     double(resident) / MiB, double(spilled) / MiB, double(embeddings.size()) / MiB,
                     double(blocks * cache_size) / MiB, gpu_caches, blocks, double(available_vram()) / MiB,
                     cfg.reserve);
        if (spilled) {
            size_t streamed = 0;
            for (auto &layer : layers) streamed += layer.copy_bytes;
            std::fprintf(stderr, "Offload: prefetch %.1f MiB, other transfers %.1f MiB per step.\n",
                         double(streamed) / MiB, double(spilled - streamed) / MiB);
        }
        reset();
    }
    // Move output pages only at a synchronized token boundary. Leave a
    // gap between the eviction and restoration thresholds to avoid thrashing.
    void rebalance() {
        const size_t free = available_vram();
        const size_t floor = cfg.reserve * MiB;
        const bool evict = free < floor;
        const size_t restore_threshold = reserve + 128 * MiB;
        if (!evict && (!spilled || free < restore_threshold)) return;
        bool changed = false;
        for (auto &page : head) {
            if (page.cached || page.host == evict) continue;
            auto &m = page.matrix;
            const size_t bytes = m.rows * ggml_row_size(m.type, m.width);
            if (evict && available_vram() >= reserve) break;
            if (!evict && available_vram() < restore_threshold + bytes) continue;
            void *dst = evict ? res.alloc(bytes, true) : res.try_device(bytes);
            if (!dst) continue;
            if (!changed) res.clear_graphs();
            check(cudaMemcpy(dst, m.data, bytes, evict ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
            res.release(m.data, page.host);
            m.data = dst;
            page.host = evict;
            if (evict) {
                resident -= bytes;
                spilled += bytes;
            } else {
                resident += bytes;
                spilled -= bytes;
            }
            changed = true;
        }
        if (changed) {
            std::fprintf(stderr, "Updated placement: %.1f MiB of weights offloaded, %.1f MiB free.\n",
                         double(spilled) / MiB, double(available_vram()) / MiB);
        }
        if (evict && available_vram() < floor)
            throw std::runtime_error("Desktop needs more VRAM than can be reclaimed from the output layer");
    }
    void project_head(int outputs) {
        int offset = 0;
        for (const auto &page : head) {
            Matrix m = page.matrix;
            if (page.cached) m.data = page.cached;
            if (!page.host || page.cached) {
                mat.run(m, logits + offset, outputs, false, vocab_size);
            } else {
                // Attention scratch is idle now. Stage contiguous transfers
                // here to avoid repeated, uncoalesced PCIe reads in GEMV.
                const size_t stride = ggml_row_size(m.type, m.width);
                for (int i = 0; i < m.rows; i += 1024) {
                    int rows = std::min(1024, m.rows - i);
                    check(cudaMemcpyAsync(work, (const char *)m.data + i * stride, rows * stride,
                                          cudaMemcpyHostToDevice, s));
                    mat.run({work, m.type, rows, m.width}, logits + offset + i, outputs, false, vocab_size);
                }
            }
            offset += m.rows;
        }
    }
    // All cache pointers and the pitch change together, only between
    // independent requests. Repartition the original allocation first, so
    // growing does not require a second copy of the model or its entire KV.
    void restore_cache() {
        if (parked) {
            for (auto &l : layers) l.cached_tail = nullptr;
            for (auto &page : head) page.cached = nullptr;
            parked->restore_arena();
            eagle = std::move(parked);
        }
        if (eagle) eagle->reset();
        if (extra_gpu) res.release(extra_gpu, false);
        if (extra_ram) res.release(extra_ram, true);
        if (helper_cache) res.release(helper_cache, helper_host);
        extra_gpu = extra_ram = nullptr;
        helper_cache = nullptr;
        cfg.context = initial_context;
        gpu_caches = base_gpu_layers;
        const size_t bytes = kv_bytes(cfg.context, cfg.kv);
        cache_stage = nullptr;
        if (gpu_caches && gpu_caches < blocks && cfg.batch > verify_max) {
            --gpu_caches;
            cache_stage = base_gpu + gpu_caches * bytes;
        }
        for (int i = 0; i < blocks; ++i) {
            auto &l = layers[i];
            l.host_cache = i >= gpu_caches;
            l.cache = l.host_cache ? base_ram + (i - gpu_caches) * bytes : base_gpu + i * bytes;
            if (l.host_cache) host_layers[i - gpu_caches] = i;
        }
    }
    // When the predictor is idle, prefer caching weight transfers that
    // serialize with attention. KV copies can overlap the preceding layers.
    size_t cache_weights(char *dst, size_t budget) {
        size_t used = 0;
        auto copy = [&](const Matrix &m, size_t bytes) {
            char *p = dst + used;
            check(cudaMemcpyAsync(p, m.data, bytes, cudaMemcpyHostToDevice, s));
            used += bytes;
            return p;
        };
        size_t tails = 0;
        for (auto &l : layers) tails += l.copy_bytes;
        if (tails && tails <= budget)
            for (auto &l : layers) l.cached_tail = copy(l.streamed, l.copy_bytes);
        for (auto &page : head) {
            if (!page.host) continue;
            const auto &m = page.matrix;
            const size_t bytes = m.rows * ggml_row_size(m.type, m.width);
            if (bytes <= budget - used) page.cached = copy(m, bytes);
        }
        if (used) check(cudaStreamSynchronize(s));
        return used;
    }
    void extend_cache(int capacity) {
        const size_t bytes = kv_bytes(capacity, cfg.kv);
        const size_t original = kv_bytes(initial_context, cfg.kv);
        const int existing = int(base_gpu_layers * original / bytes);
        const int mapped = int((blocks - gpu_caches) * original / bytes);
        if (eagle) {
            // The helper has just one layer. Keep it fast even when the
            // target has to stage some of its layers from system RAM.
            if (available_vram() >= reserve + bytes) helper_cache = res.try_device(bytes);
            helper_host = !helper_cache;
            if (helper_host) helper_cache = res.alloc(bytes, true);
        }
        const size_t free = available_vram();
        const size_t spare = free > reserve && !cfg.kv_offload ? free - reserve : 0;
        int extra = int(std::min<size_t>(blocks - existing, spare / bytes));
        while (extra && !(extra_gpu = static_cast<char *>(res.try_device(extra * bytes)))) --extra;
        gpu_caches = existing + extra;
        // For heavy spills a one-time copy of the predictor is cheaper than
        // streaming hundreds of MiB of KV on every step. Keep history lookup
        // and all target computations active. No new device allocation here.
        char *borrowed = nullptr;
        const int missing = blocks - gpu_caches;
        const size_t traffic = spilled + (missing + int(gpu_caches > 0)) * bytes;
        if (cfg.fast && eagle && missing && traffic >= 192 * MiB && eagle->arena_bytes() >= bytes) {
            check_host_memory(eagle->arena_bytes());
            borrowed = static_cast<char *>(eagle->lend_arena());
            parked = std::move(eagle);
            const size_t cached = cache_weights(borrowed, parked->arena_bytes() - bytes);
            borrowed += cached;
            const int slots = int((parked->arena_bytes() - cached) / bytes) + int(!helper_host);
            gpu_caches += std::min(missing, slots);
            std::fprintf(
                stderr,
                "Using predictor storage for %d KV layers and %.1f MiB of weights, history drafting active\n",
                std::min(missing, slots), double(cached) / MiB);
        }
        auto slot = [&](int i) {
            if (i < existing) return base_gpu + i * bytes;
            i -= existing;
            if (i < extra) return extra_gpu + i * bytes;
            i -= extra;
            if (!helper_host && i == 0) return static_cast<char *>(helper_cache);
            return borrowed + (i - int(!helper_host)) * bytes;
        };
        cache_stage = nullptr;
        if (gpu_caches && gpu_caches < blocks) {
            cache_stage = slot(--gpu_caches);
            res.init_kv_copies();
        }
        const int host = blocks - gpu_caches;
        if (host > mapped) extra_ram = static_cast<char *>(res.alloc((host - mapped) * bytes, true));
        // Spread host layers evenly, allowing preceding GPU layers to
        // overlap the transfer into a single reusable staging slot.
        int h = 0;
        for (int i = 0; i < blocks; ++i) {
            auto &l = layers[i];
            l.host_cache = (i + 1) * host / blocks > h;
            if (l.host_cache) {
                l.cache = h < mapped ? base_ram + h * bytes : extra_ram + (h - mapped) * bytes;
                host_layers[h++] = i;
            } else
                l.cache = slot(i - h);
        }
        cfg.context = capacity;
        std::fprintf(stderr, "KV growth %d -> %d rows, %d/%d layers on GPU, %.1f MiB in RAM, staging=%d\n",
                     initial_context, capacity, gpu_caches, blocks, double(host * bytes) / MiB,
                     int(bool(cache_stage)));
    }
    void reset(int required = 0) {
        if (required < 0 || required > cfg.context_limit) throw std::invalid_argument("Context limit exceeded");
        const int capacity = std::max(initial_context, required);
        if (capacity != cfg.context) {
            check(cudaStreamSynchronize(s));
            res.clear_graphs();
            restore_cache();
            if (capacity > initial_context) {
                try {
                    extend_cache(capacity);
                } catch (...) {
                    restore_cache();
                    throw;
                }
            }
        }
        if (eagle) eagle->reset(helper_cache, cfg.context);
        next_check = 0;
        output_rows = 0;
        forked = false;
        pos = 0;
        rope_offset = 0;
        saved = -1;
    }
    void transfer_cache(void *host, int first, int count, bool upload) {
        if (!count) return;
        // The FP16 layout consists of one plane per key or value head.
        static_assert(Config::kv == 16);
        constexpr size_t planes = 2 * kv_width / head_dim;
        constexpr size_t row = head_dim * sizeof(uint16_t);
        const size_t pitch = cfg.context * row;
        char *ram = static_cast<char *>(host) + first * row;
        char *gpu = cache_stage + first * row;
        check(cudaMemcpy2DAsync(upload ? gpu : ram, pitch, upload ? ram : gpu, pitch, count * row, planes,
                                upload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, s));
    }
    void prefetch_kv(int index) {
        // Fork from the target stream (including the last branch promotion)
        // and rejoin it immediately before the corresponding attention call.
        check(cudaEventRecord(res.kv_free, s));
        check(cudaStreamWaitEvent(res.kv_copies, res.kv_free));
        const auto *src = layers[host_layers[index]].cache;
        constexpr size_t row = head_dim * sizeof(uint16_t);
        const size_t pitch = cfg.context * row;
        check(cudaMemcpy2DAsync(cache_stage, pitch, src, pitch, graph_rows * row, 2 * kv_width / head_dim,
                                cudaMemcpyHostToDevice, res.kv_copies));
        check(cudaEventRecord(res.kv_ready, res.kv_copies));
    }
    void forward(int n, int outputs, bool image = false, bool sibling = false) {
        const bool pipeline = cfg.context > initial_context && cache_stage && outputs == n;
        int staged = 0;
        if (pipeline) prefetch_kv(staged);
        const bool stream_weights = res.copies && !layers.front().cached_tail;
        if (stream_weights) check(cudaEventRecord(res.consumed[0], s));
        for (int i = 0; i < blocks; i++) {
            const auto &l = layers[i];
            // Only keys and values survive the last layer of a non-final
            // prompt chunk. Avoid starting a copy we would never consume.
            const bool cache_only = i == blocks - 1 && !outputs;
            if (stream_weights && !cache_only) {
                // Slot i%2 is free after layer i-2 consumes it. This fork
                // and join are part of the captured decode graph as well.
                check(cudaStreamWaitEvent(res.copies, res.consumed[std::max(0, i - 1)]));
                check(cudaMemcpyAsync(buffers[i % 2], l.streamed.data, l.copy_bytes, cudaMemcpyHostToDevice,
                                      res.copies));
                check(cudaEventRecord(res.ready[i], res.copies));
            }
            if (eagle) eagle->capture(i, x, n);
            mat.norm_prepare(x, l.pre, norm, n);
            if (!cache_only) mat.run(l.q, a, n);
            mat.run(l.k, b, n);
            mat.run(l.v, c, n);
            const bool stage = cache_stage && l.host_cache && !cache_only && (pipeline || n > verify_max);
            if (stage) {
                if (pipeline)
                    check(cudaStreamWaitEvent(s, res.kv_ready));
                else
                    transfer_cache(l.cache, 0, pos, true);
            }
            if (!cache_only && n <= verify_max && cfg.kv == 16) {
                attention_packed(a, b, c, l.qn, l.kn, stage ? cache_stage : l.cache, cfg.context, dev_pos, work,
                                 mat.quant, n, s, rope_offset, image ? image_pos : nullptr, sibling);
            } else {
                attention(cache_only ? nullptr : a, b, c, l.qn, l.kn, stage ? cache_stage : l.cache, cfg.context,
                          cfg.kv, dev_pos, work, cache_only ? nullptr : mix, n, s, rope_offset,
                          image ? image_pos : nullptr, sibling);
                if (stage) transfer_cache(l.cache, pos, n, false);
                if (cache_only) break;
                mat.prepare(mix, l.proj.width, n);
            }
            if (stage && pipeline) {
                write_kv_rows(l.cache, cache_stage, cfg.context, dev_pos, n, s);
                if (++staged < blocks - gpu_caches) prefetch_kv(staged);
            }
            mat.run(l.proj, x, n, true);
            mat.norm_prepare(x, l.post, norm, n);
            mat.ffn(l.gate, l.up, a, b, n);
            mat.prepare(a, ff, n);
            // GEMV computes each row independently. For GEMM, reassemble
            // the original tile shape before the multiply.
            const bool join = res.copies && n > verify_max;
            if (!join) mat.run(l.down, x, n, true, hidden);
            if (res.copies) {
                if (stream_weights) check(cudaStreamWaitEvent(s, res.ready[i]));
                auto part = l.streamed;
                part.data = stream_weights ? buffers[i % 2] : l.cached_tail;
                if (join)
                    mat.run(l.down, x, n, true, hidden, &part);
                else
                    mat.run(part, x + l.down.rows, n, true, hidden);
                if (stream_weights) check(cudaEventRecord(res.consumed[i + 1], s));
            }
            // DeepStack adds a distinct vision feature after each of the first three layers.
            if (image && i < 3) add_feature(x, features + i * n * hidden, n, s);
        }
        if (outputs) {
            const auto *last = x + (n - outputs) * hidden;
            // Offload changes storage only. Always use the same GPU dot products.
            mat.norm_prepare(last, final_norm, norm, outputs);
            project_head(outputs);
            greedy(logits, dev_ids, outputs, vocab_size, s);
        }
        check(cudaGetLastError());
    }
    void consume_image(const Image &image, int batch, const std::atomic_bool *cancelled) {
        output_rows = 0;
        if (batch < 1 || batch > cfg.batch) throw std::invalid_argument("Invalid image batch size");
        const size_t rows = image.positions.size() / 3;
        if (!cfg.image || !rows || rows * 3 != image.positions.size() || rows > size_t(cfg.context - pos) ||
            image.span < 1 || size_t(image.span) > rows || image.embeddings.size() != rows * 4 * hidden)
            throw std::runtime_error("Invalid image features or context exceeded");

        saved = -1;
        auto coords = image.positions;
        for (auto &coord : coords) coord += pos + rope_offset;
        constexpr size_t stride = hidden * sizeof(float);
        for (int first = 0; first < int(rows); first += batch) {
            if (cancelled && cancelled->load()) throw std::runtime_error("Cancelled");
            rebalance();
            const int n = std::min(batch, int(rows) - first);
            check(cudaMemcpyAsync(dev_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, s));
            check(cudaMemcpyAsync(image_pos, coords.data() + 3 * first, n * 3 * sizeof(int), cudaMemcpyHostToDevice,
                                  s));
            for (int j = 0; j < 4; ++j) {
                auto *dst = j == 0 ? x : features + (j - 1) * n * hidden;
                const auto *src = image.embeddings.data() + (4 * first + j) * hidden;
                check(cudaMemcpy2DAsync(dst, stride, src, 4 * stride, stride, n, cudaMemcpyHostToDevice, s));
            }
            if (eagle) eagle->begin(pos);
            forward(n, 0, true);
            check(cudaStreamSynchronize(s));
            pos += n;
        }
        // Each patch owns a KV row, but the next text token advances by the
        // larger spatial dimension of the patch grid.
        rope_offset += image.span - int(rows);
    }
    std::vector<int> consume(std::span<const int> tokens, bool project, bool verify, bool sibling) {
        int n = int(tokens.size());
        if ((sibling && (!verify || n < 3)) || n < 1 || n > cfg.batch || pos + n > cfg.context ||
            (verify && (!project || !cfg.draft || n > cfg.draft + 1)))
            throw std::runtime_error("Invalid batch size or context exceeded");
        if (pos >= next_check) {
            rebalance();
            next_check = pos + 8;
        }
        const auto to_float = ggml_get_type_traits(emb_type)->to_float;
        for (int i = 0; i < n; i++) {
            if (tokens[i] < 0 || tokens[i] >= vocab_size) throw std::runtime_error("Invalid token");
            const auto *row = embeddings.data() + ggml_row_size(emb_type, hidden) * tokens[i];
            to_float(row, emb_cpu + i * hidden, hidden);
        }
        saved = verify ? pos : -1;
        forked = sibling;
        check(cudaMemcpyAsync(dev_pos, &pos, sizeof(pos), cudaMemcpyHostToDevice, s));
        check(cudaMemcpyAsync(x, emb_cpu, n * hidden * 4, cudaMemcpyHostToDevice, s));
        if (eagle) eagle->begin(pos);
        const int outputs = verify ? n : int(project);
        // The captured copy width covers the live prefix. Recapture only
        // at 512-row boundaries instead of transferring unused long contexts.
        if (outputs == n && cache_stage && cfg.context > initial_context) {
            const int width = std::min(cfg.context, ((pos / 512) + 1) * 512);
            if (graph_rows != width) {
                res.clear_graphs();
                graph_rows = width;
            }
        }
        if (cfg.graphs && outputs == n) {
            // Captured RoPE offsets are scalar kernel arguments.
            if (graph_offset != rope_offset) {
                res.clear_graphs();
                graph_offset = rope_offset;
            }
            auto &exec = res.graphs[n + (sibling ? verify_max + 1 : 0)];
            if (!exec) {
                check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
                forward(n, outputs, false, sibling);
                cudaGraph_t graph;
                check(cudaStreamEndCapture(s, &graph));
                auto err = cudaGraphInstantiate(&exec, graph, 0);
                cudaGraphDestroy(graph);
                check(err);
            }
            check(cudaGraphLaunch(exec, s));
        } else
            forward(n, outputs, false, sibling);
        if (outputs) check(cudaMemcpyAsync(ids_cpu, dev_ids, outputs * 4, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        pos += n;
        output_rows = outputs;
        return {ids_cpu, ids_cpu + outputs};
    }
};

Engine::Engine(const std::string &path, Config cfg) : impl(std::make_unique<Impl>(path, cfg)) {}
Engine::~Engine() = default;
void Engine::reset(int required) { impl->reset(required); }
bool Engine::predictor_active() const { return bool(impl->eagle); }
int Engine::position() const { return impl->pos; }
std::vector<int> Engine::consume(std::span<const int> tokens, bool project, bool verify, bool sibling) {
    return impl->consume(tokens, project, verify, sibling);
}
void Engine::consume_image(const Image &image, int batch, const std::atomic_bool *cancelled) {
    impl->consume_image(image, batch, cancelled);
}
std::vector<int> Engine::propose(int anchor, int count, bool &sibling) {
    sibling = false;
    if (!impl->eagle || impl->pos <= 0 || count < 0 || count > impl->cfg.draft ||
        impl->pos + count >= impl->cfg.context || anchor < 0 || anchor >= vocab_size)
        throw std::logic_error("Invalid EAGLE-3 proposal");
    std::vector<int> tokens;
    const auto type = impl->emb_type;
    for (int i = 0; i < count; ++i) {
        const auto *row = impl->embeddings.data() + ggml_row_size(type, hidden) * anchor;
        ggml_get_type_traits(type)->to_float(row, impl->emb_cpu, hidden);
        anchor = impl->eagle->predict(impl->pos, i, impl->emb_cpu);
        tokens.push_back(anchor);
        if (!impl->cfg.fast || i + 1 == count) continue;
        const auto gap = impl->eagle->gap();
        // A small top-two gap favors checking both candidates at the same
        // position. Spend another predictor pass only on clearer choices.
        if (i == 0 && gap < 2.f) {
            tokens.push_back(impl->eagle->alternative());
            sibling = true;
            break;
        }
        if (i >= 2 || gap < (i == 0 ? 3.f : 4.f)) break;
    }
    return tokens;
}
void Engine::keep_verified(int count, bool alternate) {
    if (impl->saved < 0 || count < 1 || count > impl->pos - impl->saved)
        throw std::logic_error("Invalid verified prefix");
    if (alternate) {
        if (!impl->eagle || !impl->forked || count < 2 || impl->saved + count + 1 != impl->pos)
            throw std::logic_error("Invalid alternate row");
        void *cache[blocks];
        for (int i = 0; i < blocks; ++i) cache[i] = impl->layers[i].cache;
        copy_kv(cache, impl->cfg.context, impl->pos - 2, impl->pos - 1, impl->s);
        impl->eagle->promote(count - 1);
    }
    // Causal attention already wrote the accepted rows. Rejected positions
    // cannot affect the prefix and will be overwritten on the next step.
    impl->pos = impl->saved + count;
    impl->saved = -1;
}
void Engine::read_logits(int row, std::vector<float> &values) const {
    if (row < 0 || row >= impl->output_rows) throw std::logic_error("Invalid logit row");
    values.resize(vocab_size);
    check(cudaMemcpy(values.data(), impl->logits + row * vocab_size, values.size() * sizeof(float),
                     cudaMemcpyDeviceToHost));
}
void Engine::write_logits(const std::string &path) {
    std::vector<float> values;
    read_logits(0, values);
    auto *f = std::fopen(path.c_str(), "wbx");
    if (!f) throw std::runtime_error("Cannot create logits file (already exists?)");
    const auto written = std::fwrite(values.data(), sizeof(float), values.size(), f);
    if (std::fclose(f) || written != values.size()) throw std::runtime_error("Logits write failed");
}
} // namespace qvl
