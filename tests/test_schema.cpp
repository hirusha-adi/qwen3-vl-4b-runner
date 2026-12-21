#include "schema.h"
#include <nlohmann/json.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

using Json = nlohmann::ordered_json;
using qvl::Schema;

namespace {
void check(bool ok, const std::string &message) {
    if (!ok) throw std::runtime_error(message);
}

Json one(const Json &field) {
    return {{"type", "object"},
            {"properties", {{"x", field}}},
            {"required", Json::array({"x"})},
            {"additionalProperties", false}};
}

void valid(const Json &schema, const std::string &text) {
    check(Json::accept(text), "Invalid JSON fixture");
    Schema state(schema);
    check(!state.allows("") && state.allows(text) && !state.complete(), "Rejected valid document: " + text);
    for (char c : text) {
        check(!state.complete(), "Completed too early");
        state.accept(std::string_view(&c, 1));
    }
    check(state.complete() && !state.allows("x"), "Missing stop or allowed trailing content");
}

void rejected(const Json &schema, const std::string &prefix) {
    Schema state(schema);
    check(!state.allows(prefix), "Accepted invalid prefix: " + prefix);
    try {
        state.accept(prefix);
    } catch (const std::runtime_error &) {
        check(state.allows("{"), "A failed token damaged the cursor");
        return;
    }
    throw std::runtime_error("accept did not reject invalid token");
}

void invalid(const std::string &definition) {
    try {
        Schema state(Json::parse(definition));
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Unsupported or impossible schema accepted: " + definition);
}

void objects() {
    const auto schema = Json::parse(R"({
        "type":"object",
        "properties":{
            "cat":{"type":"string"},
            "catch":{"type":"integer","enum":[10,1,-4,12]},
            "value":{"type":["integer","null"],"minimum":1,"maximum":3},
            "extra":{"type":"boolean"}
        },
        "required":["catch","value"],"additionalProperties":false
    })");
    valid(schema, R"({"catch":1,"value":null})");
    valid(schema, R"({"cat":"","catch":10,"value":3,"extra":false})");
    valid(schema, R"({"catch":-4,"value":2,"extra":true})");
    valid(schema, R"({"catch":12,"value":null})");
    for (auto prefix : {"\x60\x60\x60", "{}", R"({"value")", R"({"cat":"","cat")", R"({"catch":11)",
                        R"({"catch":1})", R"({"catch":1,"value":4)", R"({"catch":1,"value":null,})",
                        R"({"catch":1,"value":null,"other)", R"({"catch":1,"value":1}x)"})
        rejected(schema, prefix);
    const auto nullable = one(Json::parse(R"({"anyOf":[{"type":"integer","enum":[1,23]},{"type":"null"}]})"));
    valid(nullable, R"({"x":null})");
    valid(nullable, R"({"x":23})");
    rejected(nullable, R"({"x":2})");
    const auto strict = one(Json::parse(R"({"type":["null","integer"],"enum":[1],"minimum":1})"));
    rejected(strict, R"({"x":n)");
    valid(one(Json::parse(R"({"enum":[1,null]})")), R"({"x":null})");
    valid(Json::parse(R"({"type":"object","additionalProperties":false})"), "{}");
    valid(Json::parse(R"({"type":"object","properties":{"a\"b":{"type":"string"}}})"), R"({"a\"b":"c"})");
}

void numbers() {
    const auto bounded = one(Json::parse(R"({"type":"integer","minimum":120,"maximum":129})"));
    valid(bounded, R"({"x":120})");
    valid(bounded, R"({"x":129})");
    for (auto prefix : {"13", "119", "12}", "1200", "01", "1.", "-"})
        rejected(bounded, std::string(R"({"x":)") + prefix);
    const auto negative = one(Json::parse(R"({"type":"integer","minimum":-10.5,"maximum":-2.5})"));
    valid(negative, R"({"x":-10})");
    valid(negative, R"({"x":-3})");
    rejected(negative, R"({"x":-2)");
    rejected(negative, R"({"x":-11)");
    rejected(negative, R"({"x":0)");
    const auto wide = one(Json::parse(R"({"type":"integer"})"));
    valid(wide, R"({"x":-9223372036854775808})");
    valid(wide, R"({"x":9223372036854775807})");
    rejected(wide, R"({"x":9223372036854775808)");
    rejected(wide, R"({"x":-9223372036854775809)");
    const auto fraction = one(Json::parse(R"({"type":"number","minimum":-0.013,"maximum":0.001})"));
    valid(fraction, R"({"x":-0.013})");
    valid(fraction, R"({"x":0.001})");
    valid(fraction, R"({"x":0})");
    rejected(fraction, R"({"x":-0.014)");
    rejected(fraction, R"({"x":0.0011)");
    rejected(fraction, R"({"x":0.})");
    rejected(fraction, R"({"x":00)");
    const auto tiny = one(Json::parse(R"({"type":"number","minimum":1e-8,"maximum":1e-7})"));
    valid(tiny, R"({"x":0.00000001})");
    rejected(tiny, R"({"x":0.000000001)");
    const auto open = one(Json::parse(R"({"type":"integer","exclusiveMinimum":-3,"exclusiveMaximum":2})"));
    valid(open, R"({"x":-2})");
    valid(open, R"({"x":1})");
    rejected(open, R"({"x":-3})");
    rejected(open, R"({"x":2})");
    const auto interval =
        one(Json::parse(R"({"type":"number","exclusiveMinimum":0.25,"exclusiveMaximum":0.26})"));
    valid(interval, R"({"x":0.255})");
    rejected(interval, R"({"x":0.25})");
    rejected(interval, R"({"x":0.26})");
    invalid(R"({"type":"object","properties":{"x":{"type":"integer","minimum":1,"exclusiveMaximum":1}}})");
}

void strings() {
    const auto text = one(Json::parse(R"({"type":"string","minLength":1,"maxLength":2})"));
    valid(text, R"({"x":"🍉日"})");
    valid(text, R"({"x":"\uD834\uDD1E!"})");
    valid(text, R"({"x":"\u0000\n"})");
    valid(text, R"({"x":"\\\""})");
    for (auto fragment : {"\"", "abc", "\n", "\\x", "\\uDC", "\\uD800a", "\\uD800\\uA", "\xc1", "\xe0\x80",
                          "\xed\xa0", "\xf4\x90", "\x80", "\xe2\""})
        rejected(text, std::string(R"({"x":")") + fragment);
    const auto choice = one(Json::parse(R"({"type":"string","enum":["red","ready","a\"b"]})"));
    valid(choice, R"({"x":"ready"})");
    valid(choice, R"({"x":"a\"b"})");
    rejected(choice, R"({"x":"green)");
}
} // namespace

int main() try {
    objects();
    numbers();
    strings();
    invalid(R"({"type":"array"})");
    invalid(R"({"type":"object","required":["x"]})");
    invalid(R"({"type":"object","properties":{"x":{"type":"integer","minimum":4,"maximum":3}}})");
    invalid(R"({"type":"object","properties":{"x":{"type":"integer","enum":[1],"minimum":2}}})");
    invalid(R"({"type":"object","properties":{"x":{"type":"string","pattern":"x"}}})");
    invalid(R"({"type":"object","properties":{"x":{"type":"string","maxLength":-1}}})");
    invalid(R"({"type":"object","properties":{"x":{"anyOf":[{"type":"string"},{"type":"integer"}]}}})");
    std::puts("PASS JSON Schema token constraints");
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
