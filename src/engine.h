#pragma once
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace qvl {
struct Image;
struct Config {
    int context = 4096;
    static constexpr int kv = 16;
    int batch = 256;
    int reserve = 640; // MiB for desktop and lazy runtime allocations
    int draft = 0;
    std::string eagle;
    bool image = false;
    bool graphs = true;
};

class Engine {
    struct Impl;
    std::unique_ptr<Impl> impl;

  public:
    Engine(const std::string &path, Config config);
    ~Engine();
    void reset();
    // Process a chunk. A verify chunk returns the greedy next IDs for all
    // inputs. Ordinary prefill can skip the expensive vocabulary projection.
    std::vector<int> consume(std::span<const int> tokens, bool project, bool verify = false);
    void consume_image(const Image &image);
    void keep_verified(int count);
    std::vector<int> propose(int anchor, int count);
    void write_logits(const std::string &path);
    int position() const;
};
} // namespace qvl
