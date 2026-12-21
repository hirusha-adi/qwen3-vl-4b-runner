#pragma once
#include <string>
#include <vector>

namespace qvl {
struct Image {
    std::vector<float> embeddings; // Per patch: base embedding followed by three DeepStack features.
    std::vector<int> positions;    // Relative M-RoPE coordinates, interleaved (time, row, column).
    int span = 0;                  // M-RoPE positions occupied by the image.
};
Image encode_image(const std::string &model, const std::string &projector, const std::string &path);
} // namespace qvl
