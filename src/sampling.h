#pragma once

#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace qvl {
class Schema;
class Engine;
class Tokenizer;

// State lives for exactly one request. Sampling happens only for target
// predictions on the surviving branch, never for helper proposals.
class Sampler {
    double temperature;
    std::mt19937_64 random;
    Schema *schema;
    std::vector<float> logits;
    std::vector<std::pair<double, int>> ranked;

  public:
    Sampler(double temperature, uint64_t seed, Schema *schema)
        : temperature(temperature), random(seed), schema(schema) {}
    int choose(const Engine &engine, const Tokenizer &tok, int greedy, int row);
    bool complete() const;
};
} // namespace qvl
