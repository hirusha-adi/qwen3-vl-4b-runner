#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace qvl {
class Tokenizer {
    struct Impl;
    std::shared_ptr<const Impl> impl;

  public:
    explicit Tokenizer(const std::string &path);
    std::vector<int> encode(const std::string &text, bool special = true) const;
    std::string_view piece(int id) const;
    bool eog(int id) const;
};
} // namespace qvl
