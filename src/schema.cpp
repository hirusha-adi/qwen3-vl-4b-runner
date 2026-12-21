#include "schema.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace qvl {
namespace {
using Json = nlohmann::ordered_json;
using View = std::string_view;

[[noreturn]] void invalid(const std::string &message) { throw std::invalid_argument("JSON Schema: " + message); }

void keywords(const Json &obj, std::initializer_list<View> supported) {
    if (!obj.is_object()) invalid("expected an object");
    for (auto &[name, value] : obj.items()) {
        if (name == "title" || name == "description" || name == "default" || name == "examples" ||
            name == "$schema" || name == "$comment")
            continue;
        if (std::find(supported.begin(), supported.end(), name) == supported.end())
            invalid("unsupported keyword " + name);
    }
}

// Exact decimal arithmetic for prefix pruning. A signed 64-bit integer and
// 18 fractional places fit in 128 bits even after appending another digit.
using Wide = __int128_t;
constexpr Wide scale = 1000000000000000000LL;
constexpr Wide limit = (Wide(1) << 63) * scale;

Wide decimal(const Json &value) {
    if (!value.is_number()) invalid("expected a numeric bound");
    const auto spelling = value.dump();
    View s = spelling;
    const bool negative = s.starts_with('-');
    if (negative) s.remove_prefix(1);
    int places = 18;
    if (auto e = s.find_first_of("eE"); e != View::npos) {
        places += std::stoi(std::string(s.substr(e + 1)));
        s = s.substr(0, e);
    }
    if (auto dot = s.find('.'); dot != View::npos) places -= int(s.size() - dot - 1);
    Wide n = 0;
    for (char c : s) {
        if (c == '.') continue;
        if (c < '0' || c > '9' || n > limit) invalid("invalid numeric bound");
        n = 10 * n + (c - '0');
    }
    while (places < 0 && n % 10 == 0) {
        n /= 10;
        ++places;
    }
    if (places < 0) invalid("numeric bound needs more than 18 decimal places");
    for (int i = 0; i < places && n <= limit; ++i) n *= 10;
    if (n > limit) invalid("numeric bound exceeds signed 64-bit range");
    return negative ? -n : n;
}

struct Range {
    Wide lo, hi, unit;
    Range() : lo(0), hi(0), unit(1) {}

    Range(const Json &field, bool integer) {
        auto a = field.contains("minimum") ? decimal(field.at("minimum")) : -limit;
        auto b = field.contains("maximum") ? decimal(field.at("maximum")) : limit - scale;
        // Tighten by the smallest representable decimal before rounding to
        // integers. This also handles negative and fractional endpoints.
        if (field.contains("exclusiveMinimum")) a = std::max(a, decimal(field.at("exclusiveMinimum")) + 1);
        if (field.contains("exclusiveMaximum")) b = std::min(b, decimal(field.at("exclusiveMaximum")) - 1);
        if (integer) {
            a = a / scale + (a % scale > 0);
            b = b / scale - (b % scale < 0);
        }
        unit = integer ? 1 : scale;
        lo = a;
        hi = std::min(b, (limit / scale - 1) * unit);
        if (lo > hi) invalid("empty numeric range");
    }
};

struct Number {
    Wide magnitude = 0;
    Wide place = 0;
    bool negative = false;
    bool digits = false;
    bool fraction = false;

    bool read(char c, const Range &range) {
        if (c == '-' && !digits && !negative) {
            negative = true;
            return range.lo < 0;
        }
        const auto lo = negative ? std::max(Wide(1), -range.hi) : std::max(Wide(0), range.lo);
        const auto hi = negative ? -range.lo : range.hi;
        if (c == '.' && range.unit > 1 && digits && !fraction) {
            fraction = true;
            return magnitude <= hi && magnitude + place > lo;
        }
        if (c < '0' || c > '9') return false;
        if (fraction) {
            if (place == 1) return false;
            place /= 10;
            magnitude += (c - '0') * place;
            return magnitude <= hi && magnitude + place > lo;
        }
        if (digits && !magnitude) return false; // No leading zeroes.
        digits = true;
        place = range.unit;
        magnitude = magnitude * 10 + (c - '0') * place;
        // With k more digits, the current prefix can fill a whole interval.
        // Compare each interval so e.g. 12 is viable for [120,129], but 13 is not.
        for (Wide a = magnitude, width = place; a <= hi; a *= 10, width *= 10) {
            if (a + width > lo) return true;
            if (a == 0) break;
        }
        return false;
    }

    bool ends(const Range &range) const {
        if (!digits || (fraction && place == range.unit) || (negative && !magnitude)) return false;
        const auto value = negative ? -magnitude : magnitude;
        return range.lo <= value && value <= range.hi;
    }
};

struct Field {
    std::string key;
    bool required = false, string = false, numeric = false;
    std::vector<std::string> literals;
    Range range;
    size_t min_length = 0, max_length = std::numeric_limits<size_t>::max();
};

size_t length_bound(const Json &value) {
    if (!value.is_number_integer() || value < 0) invalid("expected a non-negative length");
    return value.get<size_t>();
}

Field compile_field(const std::string &name, const Json &item) {
    const Json *spec = &item;
    bool nullable_branch = false, nullable_type = false;
    if (item.contains("anyOf")) {
        keywords(item, {"anyOf"});
        const auto &branches = item.at("anyOf");
        if (!branches.is_array() || branches.size() != 2) invalid("anyOf must pair one scalar with null");
        spec = nullptr;
        for (const auto &branch : branches) {
            if (branch.is_object() && branch.contains("type") && branch.at("type") == "null") {
                keywords(branch, {"type"});
                nullable_branch = true;
            } else
                spec = &branch;
        }
        if (!nullable_branch || !spec) invalid("anyOf must pair one scalar with null");
    }
    const Json &field = *spec;
    keywords(field, {"type", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength",
                     "maxLength", "enum"});
    std::string type;
    if (field.contains("type")) {
        const auto &t = field.at("type");
        if (t.is_string())
            type = t.get<std::string>();
        else if (t.is_array() && t.size() == 2 && t[0].is_string() && t[1].is_string() &&
                 (t[0] == "null" || t[1] == "null")) {
            type = t[t[0] == "null" ? 1 : 0].get<std::string>();
            nullable_type = true;
        } else
            invalid("expected a scalar type, optionally paired with null");
    } else if (field.contains("enum")) {
        for (const auto &v : field.at("enum")) {
            if (v.is_null())
                nullable_type = true;
            else if (type.empty())
                type = v.is_string() ? "string" : "integer";
        }
        if (type.empty() && nullable_type) type = "null";
    }
    Field f;
    f.key = Json(name).dump() + ":";
    f.numeric = type == "integer" || type == "number";
    f.string = type == "string";
    if (!f.numeric && !f.string && type != "boolean" && type != "null")
        invalid("unsupported or missing type for " + name);
    if (field.contains("minimum") || field.contains("maximum") || field.contains("exclusiveMinimum") ||
        field.contains("exclusiveMaximum")) {
        if (!f.numeric) invalid("numeric bounds require a numeric type");
    }
    if (f.numeric) f.range = Range(field, type == "integer");
    if (field.contains("minLength") || field.contains("maxLength")) {
        if (!f.string) invalid("length bounds require a string");
        if (field.contains("minLength")) f.min_length = length_bound(field.at("minLength"));
        if (field.contains("maxLength")) f.max_length = length_bound(field.at("maxLength"));
        if (f.min_length > f.max_length) invalid("empty string length range");
    }

    if (field.contains("enum")) {
        const auto &values = field.at("enum");
        if (!values.is_array() || values.empty()) invalid("enum must be a non-empty array");
        for (const auto &v : values) {
            if (v.is_null()) {
                if (nullable_type || type == "null") f.literals.emplace_back("null");
            } else if (f.numeric && v.is_number_integer()) {
                auto value = decimal(v) / scale * f.range.unit;
                if (value >= f.range.lo && value <= f.range.hi) f.literals.push_back(v.dump());
            } else if (f.string && v.is_string()) {
                const auto &s = v.get_ref<const std::string &>();
                size_t length =
                    std::count_if(s.begin(), s.end(), [](unsigned char c) { return (c & 0xc0) != 0x80; });
                if (length >= f.min_length && length <= f.max_length) f.literals.push_back(v.dump());
            } else if (type == "boolean" && v.is_boolean())
                f.literals.push_back(v.dump());
            else
                invalid("enum entries must match the declared type and numeric enums must contain integers");
        }
        f.numeric = f.string = false;
    } else {
        if (type == "boolean") f.literals = {"true", "false"};
        if (nullable_type || type == "null") f.literals.emplace_back("null");
    }
    if (nullable_branch) f.literals.emplace_back("null");
    if (!f.string && !f.numeric && f.literals.empty()) invalid("empty enum after applying constraints");
    std::sort(f.literals.begin(), f.literals.end());
    return f;
}

std::vector<Field> compile(const Json &schema) {
    keywords(schema, {"type", "properties", "required", "additionalProperties"});
    if (!schema.contains("type") || schema.at("type") != "object") invalid("root type must be object");
    if (schema.contains("additionalProperties") && !schema.at("additionalProperties").is_boolean())
        invalid("additionalProperties must be boolean");
    std::unordered_set<std::string> required;
    if (schema.contains("required")) {
        const auto &r = schema.at("required");
        if (!r.is_array()) invalid("required must be an array");
        for (const auto &name : r) {
            if (!name.is_string() || !required.insert(name.get<std::string>()).second)
                invalid("required must contain unique property names");
        }
    }
    std::vector<Field> fields;
    if (schema.contains("properties")) {
        const auto &properties = schema.at("properties");
        if (!properties.is_object()) invalid("properties must be an object");
        for (const auto &[name, value] : properties.items()) {
            auto field = compile_field(name, value);
            field.required = required.erase(name) != 0;
            fields.push_back(std::move(field));
        }
    }
    if (!required.empty()) invalid("required property is not declared");
    return fields;
}

struct String {
    enum Step { text, escape, hex, pair_slash, pair_u, second_hex } step = text;
    size_t length = 0;
    int left = 0, code = 0;
    unsigned low = 0x80, high = 0xbf;

    bool read(unsigned char c, const Field &field, bool &ended) {
        if (step == pair_slash || step == pair_u) {
            if (step == pair_slash && c == '\\')
                step = pair_u;
            else if (step == pair_u && c == 'u') {
                step = second_hex;
                code = 0;
                left = 4;
            } else
                return false;
            return true;
        }
        if (step == hex || step == second_hex) {
            int nibble;
            if (c >= '0' && c <= '9')
                nibble = c - '0';
            else if (c >= 'a' && c <= 'f')
                nibble = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F')
                nibble = c - 'A' + 10;
            else
                return false;
            code = code * 16 + nibble;
            --left;
            if (step == second_hex && left == 3 && code != 13) return false;
            if (left == 2 && ((step == second_hex) != (code >= 0xdc && code <= 0xdf))) return false;
            if (!left) {
                if (code >= 0xd800 && code <= 0xdbff)
                    step = pair_slash;
                else {
                    step = text;
                    ++length;
                }
            }
            return true;
        }
        if (step == escape) {
            if (c == 'u') {
                step = hex;
                code = 0;
                left = 4;
            } else if (View("\"\\/bfnrt").find(c) != View::npos) {
                step = text;
                ++length;
            } else
                return false;
            return true;
        }
        if (left) {
            if (c < low || c > high) return false;
            low = 0x80;
            high = 0xbf;
            if (!--left) ++length;
            return true;
        }
        if (c == '"') {
            ended = true;
            return length >= field.min_length;
        }
        if (length >= field.max_length || c < 0x20) return false;
        if (c == '\\')
            step = escape;
        else if (c < 0x80)
            ++length;
        else {
            // Restrict the first continuation byte for overlong encodings,
            // surrogate code points and values above U+10FFFF.
            if (c < 0xc2 || c > 0xf4) return false;
            left = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
            if (c == 0xe0) low = 0xa0;
            if (c == 0xed) high = 0x9f;
            if (c == 0xf0) low = 0x90;
            if (c == 0xf4) high = 0x8f;
        }
        return true;
    }
};

// Candidates share their already-matched prefix. Store an index into the
// immutable schema instead of copying previous output for every logit.
struct Match {
    size_t option = 0, offset = 0;
    template <typename Word> bool read(char c, size_t end, Word word) {
        if (option >= end) return false;
        const View prefix = word(option).substr(0, offset);
        for (size_t i = option; i < end; ++i) {
            const View candidate = word(i);
            if (candidate.size() > offset && candidate[offset] == c && candidate.starts_with(prefix)) {
                option = i;
                ++offset;
                return true;
            }
        }
        return false;
    }
};

struct Cursor {
    enum Step { start, first, key, value, literal, number, string, after, done } step = start;
    size_t field = 0;
    Match match;
    String str;
    Number num;

    bool read(char c, const std::vector<Field> &fields) {
        if (step == done) return false;
        if (step == start) {
            step = first;
            return c == '{';
        }
        if (step == first || step == key) {
            // Skip optional fields but never jump over a required one.
            size_t end = field;
            while (end < fields.size() && !fields[end].required) ++end;
            if (step == first && c == '}' && end == fields.size()) {
                step = done;
                return true;
            }
            step = key;
            if (end < fields.size()) ++end;
            if (!match.read(c, end, [&](size_t i) -> View { return fields[i].key; })) return false;
            if (match.offset == fields[match.option].key.size()) {
                field = match.option;
                step = value;
                match = {};
            }
            return true;
        }
        const auto &f = fields[field];
        if (step == value) {
            if (f.string && c == '"') {
                step = string;
                str = {};
                return true;
            }
            if (f.numeric && (c == '-' || (c >= '0' && c <= '9'))) {
                step = number;
                num = {};
            } else
                step = literal;
        }
        if (step == string) {
            bool ended = false;
            if (!str.read(c, f, ended)) return false;
            if (ended) step = after;
            return true;
        }
        if (step == literal) {
            if (match.read(c, f.literals.size(), [&](size_t i) -> View { return f.literals[i]; })) return true;
            // A complete enum value can still prefix a longer one, e.g. 1 and 10.
            if (!match.offset || match.offset != f.literals[match.option].size()) return false;
        }
        if (step == number) {
            if (c != ',' && c != '}') return num.read(c, f.range);
            if (!num.ends(f.range)) return false;
        }
        ++field;
        if (c == ',') {
            step = key;
            match = {field, 0};
            return field < fields.size();
        }
        if (c != '}') return false;
        for (size_t i = field; i < fields.size(); ++i)
            if (fields[i].required) return false;
        step = done;
        return true;
    }
};
} // namespace

struct Schema::Impl {
    std::vector<Field> fields;
    Cursor cursor;

    bool advance(Cursor &state, View piece) const {
        if (piece.empty()) return false;
        for (char c : piece)
            if (!state.read(c, fields)) return false;
        return true;
    }
};

Schema::Schema(const Json &definition) : impl(std::make_unique<Impl>()) { impl->fields = compile(definition); }
Schema::~Schema() = default;
Schema::Schema(Schema &&) noexcept = default;
Schema &Schema::operator=(Schema &&) noexcept = default;

bool Schema::allows(View piece) const {
    auto probe = impl->cursor;
    return impl->advance(probe, piece);
}

void Schema::accept(View piece) {
    auto next = impl->cursor;
    if (!impl->advance(next, piece)) throw std::runtime_error("Invalid JSON token for schema");
    impl->cursor = next;
}

bool Schema::complete() const { return impl->cursor.step == Cursor::done; }
} // namespace qvl
