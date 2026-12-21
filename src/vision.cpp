#include "vision.h"
#include <llama-cpp.h>
#include <mtmd.h>
#include <mtmd-helper.h>

#include <cstdio>
#include <stdexcept>

namespace qvl {
namespace {
constexpr int hidden = 2560;
constexpr int width = 4 * hidden;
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
} // namespace

Image encode_image(const std::string &model, const std::string &projector, const std::string &path) {
    Backend backend;
    // mtmd needs the text vocabulary, M-RoPE mode and DeepStack width. Avoid loading text weights twice.
    auto mp = llama_model_default_params();
    mp.no_alloc = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    mp.n_gpu_layers = 0;
    llama_model_ptr text(llama_model_load_from_file(model.c_str(), mp));
    if (!text) throw std::runtime_error("Cannot read model metadata from " + model);
    if (llama_model_n_embd(text.get()) != hidden || llama_model_n_embd_inp(text.get()) != width)
        throw std::runtime_error("Expected Qwen3-VL-4B with three DeepStack layers");

    auto options = mtmd_context_params_default();
    options.use_gpu = true;
    options.warmup = false;
    options.print_timings = false;
    mtmd::context_ptr ctx(mtmd_init_from_file(projector.c_str(), text.get(), options));
    if (!ctx || !mtmd_support_vision(ctx.get()) || !mtmd_decode_use_mrope(ctx.get()))
        throw std::runtime_error("Cannot load Qwen3-VL vision projector " + projector);

    auto media = mtmd_helper_bitmap_init_from_file(ctx.get(), path.c_str(), false, mtmd_helper_init_opt_default());
    mtmd_helper::video_ptr video(media.video_ctx);
    mtmd::bitmap_ptr bitmap(media.bitmap);
    if (!bitmap || video || mtmd_bitmap_is_audio(bitmap.get()))
        throw std::runtime_error("Expected a readable image file: " + path);
    const mtmd_input_part part{nullptr, bitmap.get()};
    const mtmd_input_part *parts[] = {&part};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(ctx.get(), chunks.ptr.get(), parts, 1, false))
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
    if (!tokens || !n || image.span <= 0 || mtmd_decode_use_non_causal(ctx.get(), chunk))
        throw std::runtime_error("Unsupported image token layout");
    if (mtmd_encode_chunk(ctx.get(), chunk)) throw std::runtime_error("Cannot encode image " + path);
    const float *rows = mtmd_get_output_embd(ctx.get());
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
} // namespace qvl
