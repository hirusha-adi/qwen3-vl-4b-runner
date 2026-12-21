#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace qvl {

// Host storage for the taobao-mnn Qwen3-VL-4B-Instruct-Eagle3 checkpoint.
struct EagleWeights {
    explicit EagleWeights(const std::string &path);
    const uint16_t *get(const std::string &name) const;
    std::vector<int> tokens; // draft index to target token ID

  private:
    std::unique_ptr<uint16_t[]> data;
    std::unordered_map<std::string, size_t> offsets;
};

} // namespace qvl
