// Feed the pinned llama.cpp backend qvl's exact prompt IDs and time greedy generation after prefill.
#include <llama-cpp.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }
constexpr int prompt_size = 512, decoded = 128;
} // namespace

int main(int argc, char **argv) try {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: qvl-llama-bench MODEL.gguf PROMPT.ids KV_BITS REPEATS\n");
        return 2;
    }
    const int kv = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    if ((kv != 4 && kv != 8 && kv != 16) || repeats < 1 || repeats > 100)
        throw std::runtime_error("Expected KV bits 4, 8 or 16 and 1..100 repetitions");
    std::ifstream file(argv[2]);
    std::vector<llama_token> ids;
    for (llama_token id; file >> id;) ids.push_back(id);
    if (!file.eof() || ids.size() != prompt_size) throw std::runtime_error("Expected 512 prompt IDs");

    llama_backend_init();
    struct Cleanup {
        ~Cleanup() { llama_backend_free(); }
    } cleanup;
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) throw std::runtime_error("Cannot load model");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (const auto id : ids)
        if (id < 0 || id >= vocab) throw std::runtime_error("Prompt ID outside vocabulary");

    llama_sampler_ptr chain(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    llama_sampler_seq_config sampler{0, chain.get()};
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = prompt_size;
    cp.n_seq_max = cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.type_k = cp.type_v = kv == 4 ? GGML_TYPE_Q4_0 : kv == 8 ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.offload_kqv = cp.op_offload = true;
    cp.no_perf = true;
    cp.samplers = &sampler;
    cp.n_samplers = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) throw std::runtime_error("Cannot initialize context");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) throw std::runtime_error("Cannot allocate batch");

    auto run = [&](std::span<const llama_token> tokens, int start, bool project) {
        llama_batch_ext_clear(batch.get());
        for (size_t i = 0; i < tokens.size(); ++i) {
            const llama_pos pos = start + int(i);
            const int j = llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            if (j < 0 || !llama_batch_ext_set_pos(batch.get(), j, &pos) ||
                !llama_batch_ext_set_output_logits(batch.get(), j, project && i + 1 == tokens.size()))
                throw std::runtime_error("Cannot prepare batch");
        }
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()))
            throw std::runtime_error("llama_process failed");
        if (!project) {
            llama_synchronize(ctx.get());
            return llama_token(LLAMA_TOKEN_NULL);
        }
        const auto token = llama_get_sampled_token_ith(ctx.get(), -1);
        if (token == LLAMA_TOKEN_NULL) throw std::runtime_error("Backend greedy sampling unavailable");
        llama_sampler_accept(chain.get(), token);
        return token;
    };
    // Match qvl --bench's warm-up, then count the first prediction in prefill.
    run(std::span(ids).first(1), 0, true);
    run(std::span(ids).first(prompt_size - 1), 1, false);
    for (int i = 0; i < repeats; ++i) {
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        llama_sampler_reset(chain.get());
        auto start = Clock::now();
        auto token = run(ids, 0, true);
        const double pp = seconds(start);
        start = Clock::now();
        for (int j = 0; j < decoded; ++j) token = run({&token, 1}, prompt_size + j, true);
        const double tg = seconds(start);
        std::printf("run=%d prompt=%d prefill=%.1f tok/s generated=%d decode=%.2f tok/s\n", i + 1, prompt_size,
                    prompt_size / pp, decoded, decoded / tg);
    }
} catch (const std::exception &e) {
    std::fprintf(stderr, "qvl-llama-bench: %s\n", e.what());
    return 1;
}
