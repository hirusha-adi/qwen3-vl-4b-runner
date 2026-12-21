#include <llama-cpp.h>

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

int32_t integer(std::string_view s) {
    int32_t n;
    const auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (error != std::errc{} || end != s.data() + s.size()) {
        throw std::invalid_argument("Invalid integer " + std::string(s));
    }
    return n;
}

std::vector<float> evaluate(const char *path, const std::vector<llama_token> &ids, int layers) {
    const auto start = Clock::now();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {nullptr};
    mp.n_gpu_layers = layers;
    if (!layers) mp.devices = cpu_only;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    if (!model) throw std::runtime_error("Failed to load the reference model");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (const auto id : ids) {
        if (id < 0 || id >= vocab) throw std::invalid_argument("Token ID outside vocabulary");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = std::max<size_t>(512, ids.size());
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_outputs_max = 1;
    cp.offload_kqv = cp.op_offload = layers != 0;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) throw std::runtime_error("Failed to initialize the reference context");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    const auto ready = Clock::now();
    for (size_t i = 0; i < ids.size();) {
        llama_batch_ext_clear(batch.get());
        const auto end = std::min(ids.size(), i + llama_n_batch(ctx.get()));
        for (; i < end; ++i) {
            const llama_pos pos = static_cast<llama_pos>(i);
            const auto j = llama_batch_ext_add_token(batch.get(), 0, ids[i]);
            if (j < 0 || !llama_batch_ext_set_pos(batch.get(), j, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), j, i + 1 == ids.size())) {
                throw std::runtime_error("Cannot prepare token batch");
            }
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            throw std::runtime_error("Reference prompt evaluation failed");
        }
    }
    const float *logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits || !std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("Missing or nonfinite reference logits");
    }
    const auto done = Clock::now();
    const auto top = std::max_element(logits, logits + vocab) - logits;
    using Ms = std::chrono::duration<double, std::milli>;
    std::fprintf(stderr, "reference tokens=%zu vocab=%d gpu_layers=%d init_ms=%.2f eval_ms=%.2f top1=%td\n",
                 ids.size(), vocab, layers, Ms(ready - start).count(), Ms(done - ready).count(), top);
    return {logits, logits + vocab};
}
} // namespace

int main(int argc, char **argv) try {
    static_assert(sizeof(float) == 4 && std::endian::native == std::endian::little);
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "Usage: qvl-ref MODEL.gguf TOKEN_IDS.txt LOGITS.f32 [gpu_layers=0]\n");
        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
    }
    int layers = argc == 5 ? integer(argv[4]) : 0;
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("Cannot open token ID file");
    std::vector<llama_token> ids;
    for (std::string s; input >> s;) ids.push_back(integer(s));
    if (!input.eof() || ids.empty() || ids.size() > INT32_MAX) {
        throw std::runtime_error("Expected a non-empty list of token IDs");
    }
    if (fs::exists(argv[3]) && (fs::equivalent(argv[3], argv[1]) || fs::equivalent(argv[3], argv[2]))) {
        throw std::runtime_error("Logits output must be separate from both inputs");
    }
    llama_backend_init();
    struct Cleanup {
        ~Cleanup() { llama_backend_free(); }
    } cleanup;
    if (layers && !llama_supports_gpu_offload()) {
        std::fprintf(stderr, "GPU offload unavailable. Using CPU.\n");
        layers = 0;
    }
    std::vector<float> logits;
    try {
        logits = evaluate(argv[1], ids, layers);
    } catch (const std::runtime_error &e) {
        if (!layers) throw;
        std::fprintf(stderr, "%s. Retrying on CPU.\n", e.what());
        logits = evaluate(argv[1], ids, 0);
    }
    std::ofstream out(argv[3], std::ios::binary);
    out.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
    out.close();
    if (!out) throw std::runtime_error("Could not write logits");
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "qvl-ref: %s\n", e.what());
    return 1;
}
