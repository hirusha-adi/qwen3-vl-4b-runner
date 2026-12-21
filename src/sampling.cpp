#include "sampling.h"
#include "engine.h"
#include "schema.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qvl {
bool Sampler::complete() const { return schema && schema->complete(); }

int Sampler::choose(const Engine &engine, const Tokenizer &tok, int greedy, int row) {
    auto allowed = [&](int id) {
        if (tok.eog(id)) return !schema;
        const auto piece = tok.piece(id);
        return !piece.empty() && (!schema || schema->allows(piece));
    };
    int id = greedy;
    if (temperature > 0 || (schema && !allowed(greedy))) {
        engine.read_logits(row, logits);
        ranked.clear();
        ranked.reserve(logits.size());
        for (int i = 0; i < int(logits.size()); ++i) {
            double score = logits[i];
            if (!std::isfinite(score)) continue;
            if (temperature > 0) {
                // Gumbel-max samples exactly the softmax over the allowed
                // vocabulary. Midpoints avoid either endpoint of log(-log(u)).
                const double u = (double(random() >> 12) + 0.5) * 0x1p-52;
                score -= temperature * std::log(-std::log(u));
            }
            ranked.emplace_back(score, -i); // prefer smaller IDs on exact ties
        }
        // Check the most likely token first. Only build a heap when the
        // grammar actually rejects it. No top-k cutoff can hide a legal ID.
        if (ranked.empty()) throw std::runtime_error("No finite target logits");
        id = -std::max_element(ranked.begin(), ranked.end())->second;
        if (!allowed(id)) {
            std::make_heap(ranked.begin(), ranked.end());
            do {
                std::pop_heap(ranked.begin(), ranked.end());
                ranked.pop_back();
                if (ranked.empty()) throw std::runtime_error("No allowed token for the requested schema");
                id = -ranked.front().second;
            } while (!allowed(id));
        }
    }
    if (schema) schema->accept(tok.piece(id));
    return id;
}
} // namespace qvl
