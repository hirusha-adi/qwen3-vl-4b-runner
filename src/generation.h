#pragma once
#include "engine.h"
#include "tokenizer.h"
#include "vision.h"

#include <atomic>
#include <chrono>
#include <string>
#include <vector>

namespace qvl {
using Tokens = std::vector<int>;
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Options {
    qvl::Config cfg;
    std::string model = "models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf";
    std::string prompt, file, ids, logits, image;
    std::string projector = "models/mmproj-F16.gguf";
    int count = 128, repeats = 1, depth = 0;
    bool stdio = false, raw = false, bench = false, fixed_batch = false, explicit_context = false;
};

struct Generation {
    std::string text;
    int input_tokens = 0, output_tokens = 0;
    double prefill = 0, decode = 0;
    bool stopped = false;
};

class Sampler;
Tokens tokenize(const Options &o, const Tokenizer &tok);
void generate(Engine &engine, const Tokenizer &tok, const Options &o, const Tokens &prompt, const Tokens &prefix,
              const Image &image, int rep, Generation &out, Sampler *sampler = nullptr,
              const std::atomic_bool *cancelled = nullptr);

} // namespace qvl
