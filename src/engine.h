#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qvl {
struct Image;
struct Config {
    int context = 4096;
    int context_limit = 262144;
    bool kv_offload = false;
    static constexpr int kv = 16;
    int batch = 256;
    int reserve = 640; // MiB for desktop and lazy runtime allocations
    int draft = 0;
    std::string eagle;
    bool fast = false;
    bool image = false;
    bool graphs = true;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Engine(const std::string &path, Config config);
    ~Engine();
    void reset(int required = 0);
    bool predictor_active() const;
    // Process a chunk. A verify chunk returns the greedy next IDs for all
    // inputs. Ordinary prefill can skip the expensive vocabulary projection.
    std::vector<int> consume(std::span<const int> tokens, bool project, bool verify = false, bool sibling = false);
    void consume_image(const Image &image, int batch, const std::atomic_bool *cancelled = nullptr);
    void keep_verified(int count, bool alternate = false);
    std::vector<int> propose(int anchor, int count, bool &sibling);
    // Read one output row from the last target call, including a verified branch.
    void read_logits(int row, std::vector<float> &values) const;
    void write_logits(const std::string &path);
    int position() const;
};
} // namespace qvl
