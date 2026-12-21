#include "sampling.h"
#include "engine.h"
#include "schema.h"
#include "tokenizer.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

namespace qvl {
// Prepare one block ahead while the GPU computes the next target logits.
// Only the consumer advances the logical stream, once per finite logit on
// a reached row. Unused draws carry over, including across non-finite rows.
struct Sampler::Noise {
    std::vector<double> current, next;
    size_t index;
    std::mutex mutex;
    std::condition_variable_any changed;
    bool ready = false;
    // Destroy first so the stop-aware wait wakes and joins before the
    // buffers or their synchronization primitives go away.
    std::jthread producer;

    Noise(uint64_t seed, size_t count)
        : current(count), next(count), index(count), producer([this, seed](std::stop_token stop) {
              std::mt19937_64 random(seed);
              std::unique_lock lock(mutex);
              while (changed.wait(lock, stop, [this] { return !ready; })) {
                  lock.unlock();
                  for (size_t i = 0; i < next.size(); ++i) {
                      if ((i & 1023) == 0 && stop.stop_requested()) return;
                      // Midpoints avoid both endpoints of log(-log(u)).
                      const double u = (double(random() >> 12) + 0.5) * 0x1p-52;
                      next[i] = std::log(-std::log(u));
                  }
                  lock.lock();
                  ready = true;
                  changed.notify_one();
              }
          }) {}

    double take() {
        if (index == current.size()) {
            std::unique_lock lock(mutex);
            changed.wait(lock, [this] { return ready; });
            current.swap(next);
            index = 0;
            ready = false;
            changed.notify_one();
        }
        return current[index++];
    }
};

Sampler::Sampler(double temperature, uint64_t seed, Schema *schema)
    : temperature(temperature), seed(seed), schema(schema) {}
Sampler::~Sampler() = default;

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
        if (temperature > 0 && !noise) noise = std::make_unique<Noise>(seed, logits.size());
        ranked.clear();
        ranked.reserve(logits.size());
        for (int i = 0; i < int(logits.size()); ++i) {
            double score = logits[i];
            if (!std::isfinite(score)) continue;
            if (noise) score -= temperature * noise->take();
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
