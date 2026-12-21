#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <vector>

namespace qvl {
struct Image {
    std::vector<float> embeddings; // Per patch: base embedding followed by three DeepStack features.
    std::vector<int> positions;    // Relative M-RoPE coordinates, interleaved (time, row, column).
    int span = 0;                  // M-RoPE positions occupied by the image.
};
// One encoder per worker, used by the inference thread only. Metadata and the
// projector are loaded lazily, so a text-only session needs no projector file.
class Vision {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Vision(const std::string &model, const std::string &projector, int reserve_mib);
    ~Vision();
    Image encode(const std::string &path, int max_tokens, const std::atomic_bool *cancelled = nullptr);
};

Image encode_image(const std::string &model, const std::string &projector, const std::string &path);
} // namespace qvl
