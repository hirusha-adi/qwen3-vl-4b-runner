#pragma once

#include <nlohmann/json_fwd.hpp>
#include <memory>
#include <string_view>

namespace qvl {

// Incremental JSON constraint for one request. Candidate token pieces can
// start or end in the middle of a UTF-8 sequence, escape, key or number.
class Schema {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    explicit Schema(const nlohmann::ordered_json &definition);
    ~Schema();
    Schema(Schema &&) noexcept;
    Schema &operator=(Schema &&) noexcept;

    bool allows(std::string_view piece) const;
    void accept(std::string_view piece);
    bool complete() const;
};

} // namespace qvl
