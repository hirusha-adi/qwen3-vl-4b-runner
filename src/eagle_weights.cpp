#include "eagle_weights.h"
#ifdef QVL_OPENSSL
#include <openssl/evp.h>
#else
#include <hash/hash.h>
#endif
#include <nlohmann/json.hpp>

#include <bit>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>

namespace qvl {
namespace {
constexpr size_t file_bytes = 436899680;
constexpr size_t header_bytes = 1496;
constexpr size_t payload = sizeof(uint64_t) + header_bytes;
constexpr int draft_vocab = 32000, target_vocab = 151936;
constexpr auto sha256 = "f02c6c694b065450e86beb35e3ac3c2e778c26cd5aadad01fb4eb347400af832";
} // namespace

EagleWeights::EagleWeights(const std::string &path) {
    static_assert(std::endian::native == std::endian::little);
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open EAGLE-3 weights: " + path);
    if (in.tellg() != std::streamoff(file_bytes)) throw std::runtime_error("Unexpected EAGLE-3 file size");
    in.seekg(0);
    data = std::make_unique_for_overwrite<uint16_t[]>(file_bytes / sizeof(uint16_t));
    auto *bytes = reinterpret_cast<char *>(data.get());
    if (!in.read(bytes, file_bytes)) throw std::runtime_error("Cannot read EAGLE-3 weights: " + path);

    uint64_t length;
    std::memcpy(&length, bytes, sizeof(length));
    if (length != header_bytes) throw std::runtime_error("Unexpected EAGLE-3 header size");
    using Json = nlohmann::json;
    const auto header = Json::parse(bytes + sizeof(length), bytes + payload);
    // The pinned file stores tensors consecutively in this order. Derive
    // every byte range from the expected shape, never from unchecked offsets.
    size_t cursor = 0;
    auto tensor = [&](const char *name, std::initializer_list<size_t> shape, const char *dtype = "BF16",
                      size_t size = sizeof(uint16_t)) {
        for (auto dim : shape) size *= dim;
        const auto &t = header.at(name);
        if (t.at("dtype") != dtype || t.at("shape") != Json(shape) ||
            t.at("data_offsets") != Json::array({cursor, cursor + size}))
            throw std::runtime_error(std::string("Unexpected EAGLE-3 tensor layout: ") + name);
        const size_t start = payload + cursor;
        cursor += size;
        if (std::strcmp(dtype, "BF16") == 0) offsets.emplace(name, start / sizeof(uint16_t));
        return bytes + start;
    };
    const char *d2t = tensor("d2t", {draft_vocab}, "I64", sizeof(int64_t));
    tensor("fc.weight", {2560, 7680});
    tensor("lm_head.weight", {draft_vocab, 2560});
    tensor("midlayer.hidden_norm.weight", {2560});
    tensor("midlayer.input_layernorm.weight", {2560});
    tensor("midlayer.mlp.down_proj.weight", {2560, 9728});
    tensor("midlayer.mlp.gate_proj.weight", {9728, 2560});
    tensor("midlayer.mlp.up_proj.weight", {9728, 2560});
    tensor("midlayer.post_attention_layernorm.weight", {2560});
    tensor("midlayer.self_attn.k_proj.weight", {1024, 5120});
    tensor("midlayer.self_attn.o_proj.weight", {2560, 4096});
    tensor("midlayer.self_attn.q_proj.weight", {4096, 5120});
    tensor("midlayer.self_attn.v_proj.weight", {1024, 5120});
    tensor("norm.weight", {2560});
    const char *t2d = tensor("t2d", {target_vocab}, "BOOL", 1);
    if (payload + cursor != file_bytes || header.size() != offsets.size() + 3)
        throw std::runtime_error("Unexpected EAGLE-3 tensor count or payload size");

    // Each set bit in the target mask names the next draft token.
    // Check d2t[i] + i against it without adding an untrusted signed offset.
    tokens.reserve(draft_vocab);
    for (int id = 0; id < target_vocab; ++id) {
        if (!t2d[id]) continue;
        if (t2d[id] != 1 || tokens.size() == draft_vocab) throw std::runtime_error("Invalid EAGLE-3 target mask");
        int64_t delta;
        std::memcpy(&delta, d2t + tokens.size() * sizeof(delta), sizeof(delta));
        if (delta != id - int(tokens.size())) throw std::runtime_error("Inconsistent EAGLE-3 token mapping");
        tokens.push_back(id);
    }
    if (tokens.size() != draft_vocab) throw std::runtime_error("Incomplete EAGLE-3 token mapping");
#ifdef QVL_OPENSSL
    unsigned char digest[32];
    unsigned int size = 0;
    if (EVP_Digest(data.get(), file_bytes, digest, &size, EVP_sha256(), nullptr) != 1 || size != sizeof(digest))
        throw std::runtime_error("Cannot calculate EAGLE-3 checksum");
    constexpr char hex[] = "0123456789abcdef";
    std::string actual;
    for (unsigned char byte : digest) {
        actual += hex[byte >> 4];
        actual += hex[byte & 15];
    }
#else
    const auto actual = hash_sha256_hex(data.get(), file_bytes);
#endif
    if (actual != sha256) throw std::runtime_error("EAGLE-3 checksum mismatch");
}

const uint16_t *EagleWeights::get(const std::string &name) const {
    const auto it = offsets.find(name);
    if (it == offsets.end()) throw std::runtime_error("Unknown EAGLE-3 BF16 tensor: " + name);
    return data.get() + it->second;
}

} // namespace qvl
