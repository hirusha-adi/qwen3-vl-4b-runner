#include "engine.h"
#include "tokenizer.h"
#include "vision.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace {
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<int>;
double elapsed(Clock::time_point start) { return std::chrono::duration<double>(Clock::now() - start).count(); }

struct Options {
    qvl::Config cfg;
    std::string model = "models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf";
    std::string prompt, file, ids, logits, image;
    std::string projector = "models/mmproj-F16.gguf";
    int count = 128, repeats = 1, depth = 0;
    bool raw = false, bench = false, fixed_batch = false, explicit_context = false;
};

void usage() {
    std::cout << R"(qvl - Qwen3-VL-4B-Instruct text and image inference on CUDA
  -m, --model PATH    default models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf
  --image PATH        attach one image before the user message
  --mmproj PATH       vision projector (default models/mmproj-F16.gguf)
  -p, --prompt TEXT   user message (otherwise read stdin)
  -f, --file PATH     read prompt from disk
  -n, --tokens N      max output tokens (default 128)
  --raw               complete text without the Qwen chat template
  -c, --ctx N         context capacity (default prompt + requested output)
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
        if (opt == "--model" || opt == "-m")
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

Tokens tokenize(const Options &o, const qvl::Tokenizer &tok) {
    if (o.raw) return tok.encode(o.prompt);
    auto ids = tok.encode(o.cfg.image ? "<|vision_end|>" : "<|im_start|>user");
    // The separator and leading user whitespace can share a BPE token.
    auto content = tok.encode(o.cfg.image ? o.prompt : "\n" + o.prompt, false);
    auto end = tok.encode("<|im_end|>\n<|im_start|>assistant\n");
    ids.insert(ids.end(), content.begin(), content.end());
    ids.insert(ids.end(), end.begin(), end.end());
    return ids;
}

// History is append-only. A bigram index proposes an earlier continuation,
// and an exact suffix check selects among the most recent occurrences.
struct Lookup {
    const Tokens &history;
    std::unordered_multimap<uint64_t, int> hits;
    static constexpr int suffix = 2;
    int indexed = suffix;
    uint64_t hash(int end) const {
        uint64_t key = 0;
        for (int i = end - suffix; i < end; i++) key = key * 1000003 + history[i];
        return key;
    }
    Tokens propose(int limit) {
        int end = int(history.size());
        if (end < 6 || limit <= 0) return {};
        while (indexed < end) {
            hits.emplace(hash(indexed), indexed);
            ++indexed;
        }
        auto [it, stop] = hits.equal_range(hash(end));
        int best = 0, from = 0, tried = 0;
        for (; it != stop && tried++ < 16; ++it) {
            int j = it->second, len = 0;
            while (len < j && len < 64 && history[end - 1 - len] == history[j - 1 - len]) ++len;
            if (len >= suffix && len > best) {
                best = len;
                from = j;
            }
        }
        if (!best) return {};
        // A short match often predicts just punctuation. Verify one token
        // for those hits and widen the window on longer runs.
        if (best < 4)
            limit = 1;
        else if (best < 6)
            limit = std::min(3, limit);
        Tokens out;
        for (int i = 0; i < limit; i++) out.push_back(history[from + i % (end - from)]);
        return out;
    }
};

void run(qvl::Engine &engine, const qvl::Tokenizer &tok, const Options &o, const Tokens &prompt,
         const Tokens &prefix, const qvl::Image &image, int rep) {
    engine.reset();
    Tokens history = prompt;
    Lookup lookup{history, {}};
    auto start = Clock::now();
    Tokens result;
    if (o.cfg.image) {
        for (size_t i = 0; i < prefix.size(); i += o.cfg.batch)
            engine.consume(std::span(prefix).subspan(i, std::min<size_t>(o.cfg.batch, prefix.size() - i)), false);
        engine.consume_image(image);
    }
    for (size_t i = 0; i < prompt.size(); i += o.cfg.batch) {
        size_t n = std::min<size_t>(o.cfg.batch, prompt.size() - i);
        result = engine.consume(std::span(prompt).subspan(i, n), i + n == prompt.size());
    }
    double pp = elapsed(start);
    const int prompt_size = engine.position();
    if (rep == 0 && !o.logits.empty()) engine.write_logits(o.logits);
    int emitted = 0, proposed = 0, accepted = 0, steps = 0, cooldown = 0;
    int forks = 0, promoted = 0;
    auto emit = [&](int id) {
        if (!o.bench && tok.eog(id)) return false;
        if (!o.bench) std::cout << tok.piece(id) << std::flush;
        history.push_back(id);
        return ++emitted < o.count;
    };
    bool more = emit(result[0]);
    start = Clock::now();
    while (more) {
        int anchor = history.back();
        Tokens draft;
        const int limit = std::min(o.cfg.draft, o.count - emitted - 1);
        bool sibling = false;
        if (!cooldown && (o.cfg.eagle.empty() || (o.cfg.fast && limit >= 4))) draft = lookup.propose(limit);
        if (!o.cfg.eagle.empty() && limit && draft.size() < 4) {
            if (cooldown) --cooldown;
            draft = engine.propose(anchor, limit, sibling);
        }
        ++steps;
        if (draft.empty()) {
            if (cooldown) --cooldown;
            more = emit(engine.consume({&anchor, 1}, true)[0]);
            continue;
        }
        Tokens input{anchor};
        input.insert(input.end(), draft.begin(), draft.end());
        auto next = engine.consume(input, true, true, sibling);
        // The last two proposals in a fork compete for the same position.
        // Only one can belong to the verified prefix.
        const int depth = int(draft.size()) - int(sibling);
        int good = 0;
        while (good < depth && next[good] == draft[good]) ++good;
        const bool alternate = sibling && good == depth - 1 && next[good] == draft.back();
        if (sibling) ++forks;
        if (alternate) {
            ++promoted;
            ++good;
            next[good] = next.back();
        }
        accepted += good;
        proposed += draft.size();
        if (good < int(draft.size())) {
            engine.keep_verified(good + 1, alternate); // anchor and accepted proposals
            if (good == 0) cooldown = 2;
        }
        for (int j = 0; j <= good && more; j++) more = emit(next[j]);
    }
    double tg = elapsed(start);
    if (!o.bench) std::cout << '\n' << std::flush;
    int generated = std::max(0, emitted - 1);
    std::fprintf(stderr,
                 "run=%d prompt=%d prefill=%.1f tok/s ttft=%.2f ms generated=%d decode=%.2f tok/s steps=%d "
                 "accepted=%d/%d alternates=%d/%d\n",
                 rep + 1, prompt_size, prompt_size / pp, 1000 * pp, generated, tg > 0 ? generated / tg : 0.0, steps,
                 accepted, proposed, promoted, forks);
}
} // namespace

int main(int argc, char **argv) try {
    auto o = parse(argc, argv);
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
    if (!o.explicit_context && required <= 262144) o.cfg.context = int(required);
    if (required > size_t(o.cfg.context)) throw std::runtime_error("Prompt plus output exceeds the context");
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
        engine.consume(std::span(prompt).first(1), true);
        if (o.cfg.batch > 8 && prompt.size() > 1)
            engine.consume(std::span(prompt).first(std::min<size_t>(o.cfg.batch, prompt.size() - 1)), false);
    }
    for (int r = 0; r < o.repeats; r++) run(engine, tok, o, prompt, prefix, image, r);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "qvl: %s\n", e.what());
    return 1;
}
