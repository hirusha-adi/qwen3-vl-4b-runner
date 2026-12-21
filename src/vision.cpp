#include "vision.h"
#include <ggml-backend.h>
#include <llama-cpp.h>
#include <mtmd.h>
#include <mtmd-helper.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace qvl {
namespace {
constexpr int hidden = 2560;
constexpr int width = 4 * hidden;
constexpr size_t MiB = 1 << 20;
void log_errors(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
}
struct Backend {
    ggml_log_callback logger;
    void *data;
    Backend() {
        llama_log_get(&logger, &data);
        llama_log_set(log_errors, nullptr);
        mtmd_helper_log_set(log_errors, nullptr);
        llama_backend_init();
    }
    ~Backend() {
        llama_backend_free();
        mtmd_helper_log_set(nullptr, nullptr);
        llama_log_set(logger, data);
    }
};

void checkpoint(const std::atomic_bool *cancelled) {
    if (cancelled && cancelled->load()) throw std::runtime_error("Image request cancelled");
}

llama_model_ptr load_metadata(const std::string &model) {
    // mtmd needs the text vocabulary, M-RoPE mode and DeepStack width. Avoid loading text weights twice.
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    llama_model_ptr text(llama_model_load_from_file(model.c_str(), mp));
    if (!text) throw std::runtime_error("Cannot read model metadata from " + model);
    if (llama_model_n_embd(text.get()) != hidden || llama_model_n_embd_inp(text.get()) != width)
        throw std::runtime_error("Expected Qwen3-VL-4B with three DeepStack layers");

    return text;
}

// mtmd keeps callbacks for the lifetime of a projector. The request's flag
// belongs to the caller, so only borrow it on the inference thread during encode().
struct Cancellation {
    const std::atomic_bool *flag = nullptr;
    static bool proceed(float, void *data) {
        const auto *flag = static_cast<Cancellation *>(data)->flag;
        return !flag || !flag->load();
    }
    static bool evaluate(ggml_tensor *node, bool ask, void *data) {
        // Stop between Qwen3-VL encoder blocks. The scheduler can return
        // success on an early exit, so discard its result at the checkpoint.
        if (ask) return std::string_view(ggml_get_name(node)).starts_with("layer_out-");
        return proceed(0, data);
    }
};

mtmd::context_ptr load_projector(const std::string &projector, const llama_model *text, bool gpu,
                                 Cancellation *signal) {
    auto options = mtmd_context_params_default();
    options.use_gpu = gpu;
    options.warmup = false;
    options.print_timings = false;
    if (signal) {
        options.progress_callback = Cancellation::proceed;
        options.progress_callback_user_data = signal;
        // CPU image encoding can take seconds. Avoid per-layer device
        // synchronization on GPU, where the whole graph runs in one call.
        if (!gpu) {
            options.cb_eval = Cancellation::evaluate;
            options.cb_eval_user_data = signal;
        }
    }
    mtmd::context_ptr ctx(mtmd_init_from_file(projector.c_str(), text, options));
    if (signal) checkpoint(signal->flag);
    if (ctx && (!mtmd_support_vision(ctx.get()) || !mtmd_decode_use_mrope(ctx.get())))
        throw std::runtime_error("Expected a Qwen3-VL vision projector " + projector);
    return ctx;
}

// Check the same device mtmd selects when use_gpu is enabled.
size_t free_vram() {
    auto *device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!device) return 0;
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(device, &free, &total);
    return free;
}

// A worker may receive bad paths or an oversized compressed image. Validate
// the file and dimensions before decoding, then use those exact bytes.
std::vector<unsigned char> read_image(const std::string &path) {
    std::error_code ec;
    if (path.find('\0') != std::string::npos || !std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error("Expected a readable image file: " + path);
    const auto size = std::filesystem::file_size(path, ec);
    if (ec || !size || size > INT_MAX) throw std::runtime_error("Invalid image file size: " + path);
    std::ifstream file(path, std::ios::binary);
    std::vector<unsigned char> bytes(size);
    if (!file.read(reinterpret_cast<char *>(bytes.data()), size))
        throw std::runtime_error("Cannot read image " + path);
    mtmd_helper_media_meta meta{};
    if (mtmd_helper_get_media_meta(bytes.data(), bytes.size(), mtmd_helper_init_opt_default(), &meta) ||
        meta.type != MTMD_HELPER_MEDIA_TYPE_IMAGE || !meta.width || !meta.height ||
        uint64_t(meta.width) * meta.height > INT_MAX / 4)
        throw std::runtime_error("Invalid image dimensions or format: " + path);
    return bytes;
}

struct GpuBudget {
    size_t reserve;
    size_t rows = 0;

    // Leave headroom for the encoder graph and scratch space to grow.
    bool fits(size_t n) const {
        const size_t extra = n > rows ? 128 * MiB + n * (MiB / 4) : 0;
        return free_vram() >= reserve + extra;
    }
};

// A null result asks the persistent worker to switch its projector to CPU.
std::optional<Image> encode_bitmap(mtmd_context *ctx, const std::string &path, mtmd_helper_bitmap_wrapper media,
                                   int max_tokens, const std::atomic_bool *cancelled, GpuBudget *budget) {
    mtmd_helper::video_ptr video(media.video_ctx);
    mtmd::bitmap_ptr bitmap(media.bitmap);
    checkpoint(cancelled);
    if (!bitmap || video || mtmd_bitmap_is_audio(bitmap.get()))
        throw std::runtime_error("Expected a readable image file: " + path);
    const mtmd_input_part part{nullptr, bitmap.get()};
    const mtmd_input_part *parts[] = {&part};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(ctx, chunks.ptr.get(), parts, 1, false))
        throw std::runtime_error("Cannot preprocess image " + path);

    // The runner supplies its own vision start and end tags.
    const mtmd_input_chunk *chunk = nullptr;
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (chunk) throw std::runtime_error("Expected a single image chunk");
        chunk = chunks[i];
    }
    if (!chunk) throw std::runtime_error("No image chunk in " + path);
    const auto *tokens = mtmd_input_chunk_get_tokens_image(chunk);
    const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
    Image image;
    image.span = mtmd_input_chunk_get_n_pos(chunk);
    if (!tokens || !n || image.span <= 0 || mtmd_decode_use_non_causal(ctx, chunk))
        throw std::runtime_error("Unsupported image token layout");
    if (n > size_t(max_tokens)) throw std::runtime_error("Image exceeds the available context");
    checkpoint(cancelled);
    if (budget && !budget->fits(n)) return std::nullopt;
    if (mtmd_encode_chunk(ctx, chunk)) {
        if (budget) return std::nullopt;
        throw std::runtime_error("Cannot encode image " + path);
    }
    if (budget) budget->rows = std::max(budget->rows, n);
    checkpoint(cancelled);
    const float *rows = mtmd_get_output_embd(ctx);
    if (!rows) throw std::runtime_error("Missing image embeddings");
    image.embeddings.assign(rows, rows + n * width);
    image.positions.resize(n * 3);
    for (size_t i = 0; i < n; ++i) {
        const auto p = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
        image.positions[3 * i] = p.t;
        image.positions[3 * i + 1] = p.y;
        image.positions[3 * i + 2] = p.x;
    }
    return image;
}
} // namespace

struct Vision::Impl {
    std::string model, projector;
    GpuBudget budget;
    Cancellation signal;
    std::optional<Backend> backend;
    llama_model_ptr text;
    mtmd::context_ptr ctx;
    bool gpu = false;

    Impl(const std::string &model, const std::string &projector, int reserve_mib)
        : model(model), projector(projector), budget{size_t(reserve_mib) * MiB} {}

    void load(bool prefer_gpu) {
        const auto *cancelled = signal.flag;
        ctx.reset();
        checkpoint(cancelled);
        if (!backend) backend.emplace();
        if (!text) text = load_metadata(model);
        checkpoint(cancelled);
        std::error_code ec;
        const auto bytes = std::filesystem::file_size(projector, ec);
        if (ec || !bytes) throw std::runtime_error("Cannot open vision projector " + projector);
        // mtmd allocates all projector weights together. Avoid attempting a
        // device allocation unless it can coexist with the resident decoder.
        gpu = prefer_gpu && free_vram() > bytes + budget.reserve + 256 * MiB;
        if (gpu) ctx = load_projector(projector, text.get(), true, &signal);
        if (!ctx) {
            gpu = false;
            ctx = load_projector(projector, text.get(), false, &signal);
        }
        if (!ctx) throw std::runtime_error("Cannot load Qwen3-VL vision projector " + projector);
        std::fprintf(stderr, "Loaded persistent vision projector on %s\n", gpu ? "GPU" : "CPU");
    }
};

Vision::Vision(const std::string &model, const std::string &projector, int reserve_mib)
    : impl(std::make_unique<Impl>(model, projector, reserve_mib)) {}
Vision::~Vision() = default;

Image Vision::encode(const std::string &path, int max_tokens, const std::atomic_bool *cancelled) {
    if (max_tokens < 1) throw std::runtime_error("No context space left for image");
    checkpoint(cancelled);
    auto bytes = read_image(path);
    struct ClearFlag {
        Cancellation &signal;
        ~ClearFlag() { signal.flag = nullptr; }
    } clear{impl->signal};
    impl->signal.flag = cancelled;
    if (!impl->ctx) impl->load(true);
    for (;;) {
        checkpoint(cancelled);
        auto *ctx = impl->ctx.get();
        auto media = mtmd_helper_bitmap_init_from_buf(ctx, bytes.data(), bytes.size(), false,
                                                      mtmd_helper_init_opt_default());
        auto image = encode_bitmap(ctx, path, media, max_tokens, cancelled, impl->gpu ? &impl->budget : nullptr);
        if (image) return std::move(*image);
        impl->load(false);
    }
}

Image encode_image(const std::string &model, const std::string &projector, const std::string &path) {
    // The one-shot CLI releases the entire encoder before allocating the decoder.
    Backend backend;
    auto text = load_metadata(model);
    auto ctx = load_projector(projector, text.get(), true, nullptr);
    if (!ctx) throw std::runtime_error("Cannot load Qwen3-VL vision projector " + projector);
    auto media = mtmd_helper_bitmap_init_from_file(ctx.get(), path.c_str(), false, mtmd_helper_init_opt_default());
    return *encode_bitmap(ctx.get(), path, media, INT_MAX, nullptr, nullptr);
}
} // namespace qvl
