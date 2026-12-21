#include "generation.h"
#include "sampling.h"

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <unordered_map>

namespace qvl {
Tokens tokenize(const Options &o, const Tokenizer &tok) {
    if (o.raw) return tok.encode(o.prompt);
    auto ids = tok.encode(o.cfg.image ? "<|vision_end|>" : "<|im_start|>user");
    // The separator and leading user whitespace can share a BPE token.
    auto content = tok.encode(o.cfg.image ? o.prompt : "\n" + o.prompt, false);
    auto end = tok.encode("<|im_end|>\n<|im_start|>assistant\n");
    ids.insert(ids.end(), content.begin(), content.end());
    ids.insert(ids.end(), end.begin(), end.end());
    return ids;
}

namespace {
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

// Capture elapsed time even if a caller cancels midway through a phase.
struct Phase {
    double &seconds;
    Clock::time_point start = Clock::now();
    void finish() { seconds = elapsed(start); }
    ~Phase() {
        if (!seconds) finish();
    }
};
} // namespace

void generate(Engine &engine, const Tokenizer &tok, const Options &o, const Tokens &prompt, const Tokens &prefix,
              const Image &image, int rep, Generation &out, Sampler *sampler, const std::atomic_bool *cancelled) {
    auto check_cancel = [&] {
        if (cancelled && cancelled->load()) throw std::runtime_error("Cancelled");
    };
    out.input_tokens = int(prefix.size() + image.positions.size() / 3 + prompt.size());
    check_cancel();
    engine.reset(out.input_tokens + o.count - 1);
    const bool predictor = engine.predictor_active();
    Tokens history = prompt;
    Lookup lookup{history, {}};
    Phase prefill{out.prefill};
    Tokens result;
    if (o.cfg.image) {
        for (size_t i = 0; i < prefix.size(); i += o.cfg.batch) {
            check_cancel();
            engine.consume(std::span(prefix).subspan(i, std::min<size_t>(o.cfg.batch, prefix.size() - i)), false);
        }
        engine.consume_image(image, o.cfg.batch, cancelled);
    }
    for (size_t i = 0; i < prompt.size(); i += o.cfg.batch) {
        check_cancel();
        size_t n = std::min<size_t>(o.cfg.batch, prompt.size() - i);
        result = engine.consume(std::span(prompt).subspan(i, n), i + n == prompt.size());
    }
    const int prompt_size = engine.position();
    if (rep == 0 && !o.logits.empty()) engine.write_logits(o.logits);
    int &emitted = out.output_tokens;
    int proposed = 0, accepted = 0, steps = 0, cooldown = 0;
    int forks = 0, promoted = 0;
    auto select = [&](int id, int row) {
        check_cancel();
        return sampler ? sampler->choose(engine, tok, id, row) : id;
    };
    auto emit = [&](int id) {
        if (!o.bench && tok.eog(id)) {
            out.stopped = true;
            return false;
        }
        if (o.stdio)
            out.text += tok.piece(id);
        else if (!o.bench)
            std::cout << tok.piece(id) << std::flush;
        history.push_back(id);
        ++emitted;
        if (sampler && sampler->complete()) out.stopped = true;
        return !out.stopped && emitted < o.count;
    };
    const int first = select(result[0], 0);
    prefill.finish();
    bool more = emit(first);
    Phase decode{out.decode};
    while (more) {
        check_cancel();
        int anchor = history.back();
        Tokens draft;
        const int limit = std::min(o.cfg.draft, o.count - emitted - 1);
        bool sibling = false;
        if (!cooldown && (!predictor || (o.cfg.fast && limit >= 4))) draft = lookup.propose(limit);
        if (predictor && limit && draft.size() < 4) {
            if (cooldown) --cooldown;
            draft = engine.propose(anchor, limit, sibling);
        }
        ++steps;
        if (draft.empty()) {
            if (cooldown) --cooldown;
            more = emit(select(engine.consume({&anchor, 1}, true)[0], 0));
            continue;
        }
        Tokens input{anchor};
        input.insert(input.end(), draft.begin(), draft.end());
        auto next = engine.consume(input, true, true, sibling);
        // The last two proposals in a fork compete for the same position.
        // Only one can belong to the verified prefix.
        const int depth = int(draft.size()) - int(sibling);
        int good = 0;
        bool alternate = false;
        if (sibling) ++forks;
        // Sample only the rows reached in sequence. Rejected branches never
        // consume randomness or mutate the schema state.
        for (int row = 0; more; ++row) {
            const int id = select(next[row], row);
            more = emit(id);
            if (good == depth) break;
            if (id != draft[good]) {
                if (!sibling || good != depth - 1 || id != draft.back()) break;
                alternate = true;
                ++promoted;
                ++row; // use the second child's prediction on the next iteration
            }
            ++good;
        }
        accepted += good;
        proposed += draft.size();
        if (good < int(draft.size())) {
            engine.keep_verified(good + 1, alternate); // anchor and accepted proposals
            if (good == 0) cooldown = 2;
        }
    }
    decode.finish();
    if (o.stdio) return;
    const double pp = out.prefill, tg = out.decode;
    if (!o.bench) std::cout << '\n' << std::flush;
    int generated = std::max(0, emitted - 1);
    std::fprintf(stderr,
                 "run=%d prompt=%d prefill=%.1f tok/s ttft=%.2f ms generated=%d decode=%.2f tok/s steps=%d "
                 "accepted=%d/%d alternates=%d/%d\n",
                 rep + 1, prompt_size, prompt_size / pp, 1000 * pp, generated, tg > 0 ? generated / tg : 0.0, steps,
                 accepted, proposed, promoted, forks);
}
} // namespace qvl
