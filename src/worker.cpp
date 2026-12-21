#include "worker.h"
#include "generation.h"
#include "sampling.h"
#include "schema.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <thread>

namespace qvl {
namespace {
using Json = nlohmann::ordered_json;

struct Task {
    Json request, id;
    std::string error;
    std::atomic_bool cancelled{false};
};

bool valid_id(const Json &id) { return id.is_string() || id.is_number_integer(); }

// Only the inference thread touches CUDA, the tokenizer and the vision
// encoder. The reader stays responsive even when a GPU call blocks.
class Inbox {
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::shared_ptr<Task>> pending;
    bool closed = false;

    void receive(const std::string &line) {
        auto task = std::make_shared<Task>();
        try {
            auto &r = task->request;
            if (line.find('\0') != std::string::npos) throw std::invalid_argument("Invalid JSON");
            r = Json::parse(line, [](int depth, Json::parse_event_t, Json &) {
                if (depth > 64) throw std::invalid_argument("Request nesting is too deep");
                return true;
            });
            if (!r.is_object()) throw std::invalid_argument("Expected a JSON object");
            if (r.contains("id") && valid_id(r.at("id"))) task->id = r.at("id");
            if (r.contains("cancel")) {
                if (r.size() != 1 || !valid_id(r.at("cancel")))
                    throw std::invalid_argument("Expected a cancel control with one request ID");
                // Compare canonical spellings. JSON's mixed signed/unsigned
                // equality can otherwise equate -1 with UINT64_MAX.
                const auto target = r.at("cancel").dump();
                std::lock_guard lock(mutex);
                for (const auto &item : pending) {
                    if (item->id.dump() == target) {
                        item->cancelled = true;
                        break;
                    }
                }
                return; // Cancellation has no independent response.
            }
            if (task->id.is_null()) throw std::invalid_argument("id must be a string or integer");
        } catch (const Json::exception &) {
            task->error = "Invalid JSON";
        } catch (const std::exception &e) {
            task->error = e.what();
        }
        {
            std::lock_guard lock(mutex);
            pending.push_back(std::move(task));
        }
        ready.notify_one();
    }

  public:
    void read() {
        std::string line;
        while (std::getline(std::cin, line)) receive(line);
        {
            std::lock_guard lock(mutex);
            closed = true;
        }
        ready.notify_one();
    }
    std::shared_ptr<Task> next() {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return closed || !pending.empty(); });
        return pending.empty() ? nullptr : pending.front();
    }
    void finish() {
        // Keep the active task visible for cancellation until this boundary.
        std::lock_guard lock(mutex);
        pending.pop_front();
    }
};

uint64_t integer(const Json &value, const char *name) {
    if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0))
        throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
    return value.get<uint64_t>();
}

std::string field(const Json &r, const char *name) {
    if (!r.contains(name) || !r.at(name).is_string() || r.at(name).get_ref<const std::string &>().empty())
        throw std::invalid_argument(std::string(name) + " must be a non-empty string");
    return r.at(name).get<std::string>();
}

struct Response {
    Generation result;
    double image_seconds = 0;
    Clock::time_point start = Clock::now();
    std::string error;

    Json serialize(const Task &task) {
        const bool cancelled = task.cancelled.load();
        const char *reason = cancelled        ? "cancelled"
                             : !error.empty() ? "error"
                             : result.stopped ? "stop"
                                              : "length";
        if (cancelled || !error.empty() || (task.request.contains("json_schema") && !result.stopped))
            result.text.clear();
        return {{"id", task.id},
                {"text", result.text},
                {"finish_reason", reason},
                {"input_tokens", result.input_tokens},
                {"output_tokens", result.output_tokens},
                {"timing",
                 {{"total_ms", 1000 * elapsed(start)},
                  {"image_ms", 1000 * image_seconds},
                  {"prefill_ms", 1000 * result.prefill},
                  {"decode_ms", 1000 * result.decode}}},
                {"error", cancelled || error.empty() ? Json(nullptr) : Json(error)}};
    }
};

void infer(const Options &defaults, const Task &task, Response &reply, const Tokenizer &tok, Engine &engine,
           Vision &vision) {
    const auto &r = task.request;
    for (auto &[name, value] : r.items()) {
        if (name != "id" && name != "prompt" && name != "max_tokens" && name != "image" && name != "temperature" &&
            name != "seed" && name != "json_schema")
            throw std::invalid_argument("Unknown request field: " + name);
    }
    Options o = defaults;
    o.prompt = field(r, "prompt");
    if (r.contains("image")) {
        o.image = field(r, "image");
        if (o.image.find('\0') != std::string::npos) throw std::invalid_argument("Invalid image path");
    }
    o.cfg.image = !o.image.empty();
    if (r.contains("max_tokens")) {
        const auto n = integer(r.at("max_tokens"), "max_tokens");
        if (n < 1 || n > 262144) throw std::invalid_argument("max_tokens must be between 1 and 262144");
        o.count = int(n);
    }
    double temperature = 0;
    if (r.contains("temperature")) {
        if (!r.at("temperature").is_number()) throw std::invalid_argument("temperature must be a number");
        temperature = r.at("temperature").get<double>();
        if (!std::isfinite(temperature) || temperature < 0 || temperature > 2)
            throw std::invalid_argument("temperature must be between 0 and 2");
    }
    uint64_t seed = 0;
    if (r.contains("seed"))
        seed = integer(r.at("seed"), "seed");
    else if (temperature > 0)
        seed = std::random_device{}();

    std::optional<Schema> schema;
    if (r.contains("json_schema")) {
        schema.emplace(r.at("json_schema"));
        o.prompt += "\n\nRespond only with compact JSON matching this schema. Use the given property order.\n";
        o.prompt += r.at("json_schema").dump();
    }
    std::optional<Sampler> sampler;
    if (schema || temperature > 0) sampler.emplace(temperature, seed, schema ? &*schema : nullptr);

    auto prompt = tokenize(o, tok);
    Tokens prefix;
    Image image;
    if (o.cfg.image) prefix = tok.encode("<|im_start|>user\n<|vision_start|>");
    const auto text_tokens = prefix.size() + prompt.size();
    const auto required = text_tokens + o.count - 1;
    if (required > size_t(o.cfg.context_limit))
        throw std::invalid_argument("Prompt plus max_tokens exceeds the worker context limit");
    if (task.cancelled) return;
    if (o.cfg.image) {
        const auto start = Clock::now();
        try {
            image = vision.encode(o.image, o.cfg.context_limit - int(required), &task.cancelled);
        } catch (...) {
            reply.image_seconds = elapsed(start);
            throw;
        }
        reply.image_seconds = elapsed(start);
    }
    const auto prompt_size = text_tokens + image.positions.size() / 3;
    if (!o.fixed_batch) o.cfg.batch = prompt_size <= 64 ? 8 : std::min<int>(512, prompt_size);
    generate(engine, tok, o, prompt, prefix, image, 0, reply.result, sampler ? &*sampler : nullptr,
             &task.cancelled);
    if (schema && reply.result.stopped && (!schema->complete() || !Json::accept(reply.result.text)))
        throw std::runtime_error("Invalid structured response");
}
} // namespace

int worker(const Options &o) {
    const auto start = Clock::now();
    Tokenizer tok(o.model);
    Engine engine(o.model, o.cfg);
    Vision vision(o.model, o.projector, o.cfg.reserve);
    std::fprintf(stderr, "qvl worker ready load=%.2f s context=%d batch=%d draft=%d\n", elapsed(start),
                 o.cfg.context, o.cfg.batch, o.cfg.draft);
    std::cin.tie(nullptr);
    Inbox inbox;
    std::thread reader(&Inbox::read, &inbox);
    while (auto task = inbox.next()) {
        Response reply;
        reply.error = task->error;
        try {
            if (reply.error.empty() && !task->cancelled) infer(o, *task, reply, tok, engine, vision);
        } catch (const std::exception &e) {
            reply.error = e.what();
        }
        inbox.finish();
        // A discarded request should not leave its extra pinned pages or
        // GPU allocations attached to an idle worker.
        if (task->cancelled || !reply.error.empty()) engine.reset();
        // A text token limit may split a UTF-8 character. Keep the transport
        // valid, even in this case. Structured text has already passed strict parsing.
        std::cout << reply.serialize(*task).dump(-1, ' ', false, Json::error_handler_t::replace) << '\n'
                  << std::flush;
    }
    reader.join();
    return 0;
}
} // namespace qvl
