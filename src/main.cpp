#include "generation.h"
#include "worker.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace qvl;

void usage() {
    std::cout << R"(qvl - Qwen3-VL-4B-Instruct text and image inference on CUDA
  --stdio             persistent JSON Lines worker (initial context 2048, 1024 with --fast)
  -m, --model PATH    default models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf
  --image PATH        attach one image before the user message
  --mmproj PATH       vision projector (default models/mmproj-F16.gguf)
  -p, --prompt TEXT   user message (otherwise read stdin)
  -f, --file PATH     read prompt from disk
  -n, --tokens N      max output tokens (default 128)
  --raw               complete text without the Qwen chat template
  -c, --ctx N         initial context capacity, grows to fit each request
  --ctx-limit N       hard cap on total KV rows (default 262144)
  --kv-offload        use system RAM for KV growth even with spare VRAM
  --kv 16             FP16 key and value cache (always enabled)
  --batch N           prompt chunk size 1..512 (default adaptive)
  --reserve N         free VRAM target in MiB (640, or 320 with --fast)
  --vram-headroom N   alias for --reserve
  --draft N           maximum proposed tokens per step (0..7, default 0)
  --fast              adaptive verified drafting with models/eagle3/model.safetensors
  --eagle PATH        EAGLE-3 predictor weights (default 2 proposals)
  --no-graph          submit decode kernels individually
  --bench N           repeat after warm-up, measure fixed length, suppress output
  --depth N           cycle prompt to exactly N input tokens for benchmarking
  --ids PATH          save prompt token IDs for qvl-ref
  --logits PATH       save raw FP32 next-token logits after prompt
)";
}
Options parse(int argc, char **argv) {
    Options o;
    bool explicit_draft = false, explicit_reserve = false;
    for (int i = 1; i < argc; ++i) {
        std::string opt = argv[i];
        auto next = [&] {
            if (++i == argc) throw std::runtime_error("Missing value for " + opt);
            return std::string_view(argv[i]);
        };
        auto number = [&](int lo, int hi) {
            auto s = next();
            int x;
            auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), x);
            if (e != std::errc() || p != s.end() || x < lo || x > hi)
                throw std::runtime_error("Invalid " + opt + " value");
            return x;
        };
        if (opt == "--stdio")
            o.stdio = true;
        else if (opt == "--kv-offload")
            o.cfg.kv_offload = true;
        else if (opt == "--ctx-limit")
            o.cfg.context_limit = number(1, 262144);
        else if (opt == "--model" || opt == "-m")
            o.model = next();
        else if (opt == "--compact")
            throw std::runtime_error("--compact was lossy. Use the original GGUF instead.");
        else if (opt == "--image") {
            if (!o.image.empty()) throw std::runtime_error("Only one image is supported");
            o.image = next();
        } else if (opt == "--mmproj")
            o.projector = next();
        else if (opt == "--prompt" || opt == "-p")
            o.prompt = next();
        else if (opt == "--file" || opt == "-f")
            o.file = next();
        else if (opt == "--raw")
            o.raw = true;
        else if (opt == "--gpu-head")
            continue; // Compatibility: the output projection always runs on the GPU.
        else if (opt == "--no-graph")
            o.cfg.graphs = false;
        else if (opt == "--ids")
            o.ids = next();
        else if (opt == "--logits")
            o.logits = next();
        else if (opt == "--tokens" || opt == "-n")
            o.count = number(1, 262144);
        else if (opt == "--bench") {
            o.bench = true;
            o.repeats = number(1, 100);
        } else if (opt == "--depth")
            o.depth = number(1, 262144);
        else if (opt == "--ctx" || opt == "-c") {
            o.cfg.context = number(1, 262144);
            o.explicit_context = true;
        } else if (opt == "--batch") {
            o.cfg.batch = number(1, 512);
            o.fixed_batch = true;
        } else if (opt == "--reserve" || opt == "--vram-headroom") {
            explicit_reserve = true;
            o.cfg.reserve = number(0, 8192);
        } else if (opt == "--fast")
            o.cfg.fast = true;
        else if (opt == "--eagle")
            o.cfg.eagle = next();
        else if (opt == "--draft") {
            explicit_draft = true;
            o.cfg.draft = number(0, 7);
        } else if (opt == "--kv") {
            if (number(4, 16) != qvl::Config::kv)
                throw std::runtime_error("Quantized KV caches change model output. Use --kv 16 or omit --kv.");
        } else if (opt == "-h" || opt == "--help") {
            usage();
            std::exit(0);
        } else
            throw std::runtime_error("Unknown option " + opt);
    }
    if (o.cfg.fast) {
        if (!explicit_reserve) o.cfg.reserve = 320;
        if (!explicit_draft) {
            if (o.fixed_batch && o.cfg.batch < 2) throw std::runtime_error("--fast requires --batch >= 2");
            o.cfg.draft = std::min(7, o.cfg.batch - 1);
        }
        if (o.cfg.eagle.empty()) o.cfg.eagle = "models/eagle3/model.safetensors";
    }
    if (!o.cfg.eagle.empty() && !o.cfg.draft) {
        if (explicit_draft) throw std::runtime_error("--eagle requires at least one proposal");
        o.cfg.draft = 2;
    }
    if (o.explicit_context && o.cfg.context > o.cfg.context_limit)
        throw std::runtime_error("--ctx cannot exceed --ctx-limit");
    if (o.stdio) {
        if (o.raw || o.bench || o.depth || !o.ids.empty() || !o.logits.empty() || !o.prompt.empty() ||
            !o.file.empty() || !o.image.empty())
            throw std::runtime_error("--stdio accepts prompts and images only through JSON Lines");
        if (!o.explicit_context) o.cfg.context = std::min(o.cfg.fast ? 1024 : 2048, o.cfg.context_limit);
        if (!o.fixed_batch) o.cfg.batch = 512;
        o.cfg.image = true; // Allocate image scratch once, even if the first request is text.
        return o;
    }
    o.cfg.image = !o.image.empty();
    if (o.cfg.image && (o.raw || o.depth || !o.ids.empty()))
        throw std::runtime_error("--raw, --depth and --ids require a text-only prompt");
    if (o.depth && !o.bench) throw std::runtime_error("--depth requires --bench");
    if (!o.file.empty()) {
        if (!o.prompt.empty()) throw std::runtime_error("Specify a prompt or a file");
        std::ifstream in(o.file);
        if (!in) throw std::runtime_error("Cannot read " + o.file);
        o.prompt.assign(std::istreambuf_iterator<char>(in), {});
    } else if (o.prompt.empty())
        o.prompt.assign(std::istreambuf_iterator<char>(std::cin), {});
    if (o.prompt.empty()) throw std::runtime_error("Empty prompt");
    return o;
}

} // namespace

int main(int argc, char **argv) try {
    auto o = parse(argc, argv);
    if (o.stdio) return qvl::worker(o);
    auto start = Clock::now();
    qvl::Tokenizer tok(o.model);
    auto prompt = tokenize(o, tok);
    if (prompt.empty()) throw std::runtime_error("Tokenizer returned no prompt");
    if (o.depth) {
        auto orig = prompt.size();
        prompt.resize(o.depth);
        for (size_t i = orig; i < prompt.size(); i++) prompt[i] = prompt[i % orig];
    }
    Tokens prefix;
    qvl::Image image;
    if (o.cfg.image) {
        prefix = tok.encode("<|im_start|>user\n<|vision_start|>");
        const auto encode_start = Clock::now();
        image = qvl::encode_image(o.model, o.projector, o.image);
        std::fprintf(stderr, "image_tokens=%zu rope_span=%d image_encode=%.2f ms\n", image.positions.size() / 3,
                     image.span, 1000 * elapsed(encode_start));
    }
    const size_t prompt_size = prefix.size() + image.positions.size() / 3 + prompt.size();
    const auto required = prompt_size + o.count - 1;
    if (required > size_t(o.cfg.context_limit)) throw std::runtime_error("Prompt plus output exceeds --ctx-limit");
    if (!o.explicit_context) o.cfg.context = std::min(o.cfg.fast ? 1024 : 2048, int(required));
    if (!o.fixed_batch) o.cfg.batch = prompt_size <= 64 ? 8 : std::min<int>(512, prompt_size);
    if (o.cfg.draft && o.cfg.batch < o.cfg.draft + 1)
        throw std::runtime_error("Increase --batch to cover --draft + 1");
    if (!o.ids.empty()) {
        FILE *f = std::fopen(o.ids.c_str(), "wx");
        if (!f) throw std::runtime_error("Cannot create token ID file (already exists?)");
        for (int id : prompt) std::fprintf(f, "%d ", id);
        if (std::fclose(f)) throw std::runtime_error("Token ID write failed");
    }
    qvl::Engine engine(o.model, o.cfg);
    const char *mode = o.cfg.fast ? "adaptive" : !o.cfg.eagle.empty() ? "eagle" : o.cfg.draft ? "suffix" : "off";
    std::fprintf(stderr, "load=%.2f s context=%d kv=%d batch=%d graphs=%d draft=%d predictor=%s\n", elapsed(start),
                 o.cfg.context, o.cfg.kv, o.cfg.batch, int(o.cfg.graphs), o.cfg.draft, mode);
    if (o.bench) {
        engine.reset(int(required));
        engine.consume(std::span(prompt).first(1), true);
        if (o.cfg.batch > 8 && prompt.size() > 1)
            engine.consume(std::span(prompt).first(std::min<size_t>(o.cfg.batch, prompt.size() - 1)), false);
    }
    for (int r = 0; r < o.repeats; r++) {
        Generation output;
        generate(engine, tok, o, prompt, prefix, image, r, output);
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "qvl: %s\n", e.what());
    return 1;
}
