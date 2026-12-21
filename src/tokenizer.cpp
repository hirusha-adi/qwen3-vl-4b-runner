#include "tokenizer.h"
#include <ggml-cpp.h>
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace qvl {
namespace {
using View = std::string_view;
// Qwen3-VL uses Qwen2's pre-tokenizer.
constexpr auto pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// GPT-2 maps the 68 bytes outside its printable set to U+0100 and up.
std::string decode_bytes(View encoded) {
    static constexpr auto inverse = [] {
        std::array<int, 324> bytes{};
        bytes.fill(-1);
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            const bool escaped = b <= 32 || (127 <= b && b <= 160) || b == 173;
            bytes[escaped ? extra++ : b] = b;
        }
        return bytes;
    }();
    std::string result;
    for (size_t i = 0; i < encoded.size(); ++i) {
        unsigned cp = static_cast<unsigned char>(encoded[i]);
        if (cp >= 128) {
            if (cp < 194 || cp > 197 || ++i == encoded.size() || (encoded[i] & 192) != 128)
                throw std::runtime_error("Invalid byte alphabet in GGUF");
            cp = ((cp & 31) << 6) | (encoded[i] & 63);
        }
        if (cp >= inverse.size() || inverse[cp] < 0) throw std::runtime_error("Invalid GPT-2 byte");
        result.push_back(static_cast<char>(inverse[cp]));
    }
    return result;
}

uint64_t pair_key(int a, int b) { return (uint64_t(a) << 32) | uint32_t(b); }
} // namespace

struct Tokenizer::Impl {
    struct Rule {
        int left, right, result;
    };
    struct Special {
        int id;
        bool control;
    };
    std::array<int, 256> byte_ids;
    std::vector<std::string> pieces;
    std::vector<int> stops;
    std::array<std::vector<Special>, 256> specials;
    std::unordered_map<uint64_t, int> ranks;
    std::vector<Rule> rules;
    std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)> regex{nullptr, pcre2_code_free};

    explicit Impl(const std::string &path) {
        gguf_context_ptr meta(gguf_init_from_file(path.c_str(), {true, nullptr}));
        auto *ctx = meta.get();
        if (!ctx) throw std::runtime_error("Cannot load tokenizer metadata");
        auto key = [&](const char *name, gguf_type type, gguf_type elem = GGUF_TYPE_STRING) {
            const auto k = gguf_find_key(ctx, name);
            if (k < 0 || gguf_get_kv_type(ctx, k) != type ||
                (type == GGUF_TYPE_ARRAY && gguf_get_arr_type(ctx, k) != elem))
                throw std::runtime_error(std::string("Missing or invalid GGUF key ") + name);
            return k;
        };
        const View arch = gguf_get_val_str(ctx, key("general.architecture", GGUF_TYPE_STRING));
        const View pre = gguf_get_val_str(ctx, key("tokenizer.ggml.pre", GGUF_TYPE_STRING));
        if (arch != "qwen3vl" || pre != "qwen2") throw std::runtime_error("Expected a Qwen3-VL (qwen2) tokenizer");
        const auto tokens = key("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY);
        const auto merges = key("tokenizer.ggml.merges", GGUF_TYPE_ARRAY);
        const auto kinds = key("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32);
        const auto *kind = static_cast<const int32_t *>(gguf_get_arr_data(ctx, kinds));
        const auto count = gguf_get_arr_n(ctx, tokens);
        if (gguf_get_arr_n(ctx, kinds) != count) throw std::runtime_error("Token type count mismatch");
        stops.push_back(gguf_get_val_u32(ctx, key("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32)));
        std::unordered_map<View, int> ids;
        ids.reserve(count);
        pieces.resize(count);
        byte_ids.fill(-1);
        for (size_t i = 0; i < count; ++i) {
            const View s = gguf_get_arr_str(ctx, tokens, i);
            if (kind[i] == 1) {
                ids.emplace(s, i);
                pieces[i] = decode_bytes(s);
                if (pieces[i].size() == 1) byte_ids[static_cast<unsigned char>(pieces[i][0])] = i;
            } else if ((kind[i] == 3 || kind[i] == 4) && !s.empty()) {
                pieces[i] = s;
                specials[static_cast<unsigned char>(s.front())].push_back({int(i), kind[i] == 3});
                if (s == "<|endoftext|>" || s == "<|im_end|>" || s == "<|fim_pad|>" || s == "<|repo_name|>" ||
                    s == "<|file_sep|>")
                    stops.push_back(i);
            }
        }
        if (std::find(byte_ids.begin(), byte_ids.end(), -1) != byte_ids.end())
            throw std::runtime_error("Incomplete GGUF byte vocabulary");
        const size_t n = gguf_get_arr_n(ctx, merges);
        ranks.reserve(n);
        rules.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const View rule = gguf_get_arr_str(ctx, merges, i);
            const auto pos = rule.find(' ');
            if (pos == View::npos) throw std::runtime_error("Invalid BPE merge");
            const auto a = rule.substr(0, pos), b = rule.substr(pos + 1);
            const int l = ids.at(a), r = ids.at(b);
            ranks.emplace(pair_key(l, r), i);
            rules.push_back({l, r, ids.at(std::string(a).append(b))});
        }
        int error;
        PCRE2_SIZE offset;
        regex.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                                  PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED, &error, &offset, nullptr));
        if (!regex) throw std::runtime_error("Failed to compile Qwen token pattern");
        pcre2_jit_compile(regex.get(), PCRE2_JIT_COMPLETE);
    }

    void merge(View word, std::vector<int> &out) const {
        struct Node {
            int id, prev, next;
        };
        std::vector<Node> nodes;
        nodes.reserve(word.size());
        for (unsigned char b : word) {
            const int i = int(nodes.size());
            nodes.push_back({byte_ids[b], i - 1, i + 1});
        }
        const int end = int(nodes.size());
        using Pair = std::pair<int, int>; // merge rank, then leftmost position
        std::priority_queue<Pair, std::vector<Pair>, std::greater<>> heap;
        auto enqueue = [&](int i) {
            if (i < 0 || nodes[i].next == end) return;
            auto it = ranks.find(pair_key(nodes[i].id, nodes[nodes[i].next].id));
            if (it != ranks.end()) heap.emplace(it->second, i);
        };
        for (int i = 0; i < end; ++i) enqueue(i);
        while (!heap.empty()) {
            const auto [rank, i] = heap.top();
            heap.pop();
            auto &left = nodes[i];
            const auto &rule = rules[rank];
            // A neighboring merge may already have invalidated this candidate.
            if (left.id != rule.left || left.next == end || nodes[left.next].id != rule.right) continue;
            auto &right = nodes[left.next];
            left.id = rule.result;
            right.id = -1;
            left.next = right.next;
            if (left.next != end) nodes[left.next].prev = i;
            enqueue(left.prev);
            enqueue(i);
        }
        for (int i = 0; i != end; i = nodes[i].next) out.push_back(nodes[i].id);
    }
};

Tokenizer::Tokenizer(const std::string &path) : impl(std::make_shared<Impl>(path)) {}

std::vector<int> Tokenizer::encode(const std::string &text, bool special) const {
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
        pcre2_match_data_create_from_pattern(impl->regex.get(), nullptr), pcre2_match_data_free);
    if (!match) throw std::bad_alloc();
    std::vector<int> out;
    out.reserve(text.size());
    std::unordered_map<View, std::pair<size_t, size_t>> cache;
    auto ordinary = [&](View span) {
        for (size_t pos = 0; pos < span.size();) {
            // PCRE2 validates the whole span on the first match.
            const int rc = pcre2_match(impl->regex.get(), reinterpret_cast<PCRE2_SPTR>(span.data()), span.size(),
                                       pos, pos ? PCRE2_NO_UTF_CHECK : 0, match.get(), nullptr);
            if (rc < 1) throw std::runtime_error("Cannot tokenize prompt. Expected UTF-8 text.");
            const auto end = pcre2_get_ovector_pointer(match.get())[1];
            const View word = span.substr(pos, end - pos);
            pos = end;
            if (auto it = cache.find(word); it != cache.end()) {
                const auto [first, last] = it->second;
                for (auto j = first; j < last; ++j) out.push_back(out[j]);
            } else {
                const auto first = out.size();
                impl->merge(word, out);
                if (cache.size() < 16384) cache.emplace(word, std::pair{first, out.size()});
            }
        }
    };
    const View input = text;
    size_t start = 0;
    for (size_t pos = 0; pos < text.size();) {
        int token = -1;
        for (const auto &s : impl->specials[static_cast<unsigned char>(text[pos])]) {
            if ((!s.control || special) && input.substr(pos).starts_with(impl->pieces[s.id]) &&
                (token < 0 || impl->pieces[s.id].size() > impl->pieces[token].size()))
                token = s.id;
        }
        if (token < 0) {
            ++pos;
            continue;
        }
        ordinary(input.substr(start, pos - start));
        out.push_back(token);
        pos += impl->pieces[token].size();
        start = pos;
    }
    ordinary(input.substr(start));
    return out;
}

std::string_view Tokenizer::piece(int id) const { return impl->pieces.at(id); }
bool Tokenizer::eog(int id) const {
    return std::find(impl->stops.begin(), impl->stops.end(), id) != impl->stops.end();
}
} // namespace qvl
