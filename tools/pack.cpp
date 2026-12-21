#include <ggml-cpp.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using File = std::unique_ptr<FILE, int (*)(FILE *)>;
using Bytes = std::vector<unsigned char>;
namespace fs = std::filesystem;

struct Source {
    size_t offset, bytes;
    ggml_type type;
};

void write_bytes(FILE *out, const Bytes &data, size_t n) {
    if (std::fwrite(data.data(), 1, n, out) != n) {
        throw std::runtime_error("Write failed. Check available disk space.");
    }
}

// Each job works on complete rows, so no quantization blocks cross job boundaries.
void stream_tensor(FILE *in, FILE *out, Source src, int64_t width, bool convert) {
    if (std::fseek(in, static_cast<long>(src.offset), SEEK_SET) != 0) {
        throw std::runtime_error("Could not seek to tensor data");
    }
    const size_t stride = convert ? ggml_row_size(src.type, width) : 1;
    const size_t packed = convert ? ggml_row_size(GGML_TYPE_Q4_K, width) : 1;
    const size_t batch = std::min(src.bytes / stride, (8u << 20) / stride);
    if (!batch || src.bytes % stride) {
        throw std::runtime_error("Invalid tensor row size");
    }
    Bytes input(batch * stride), output(convert ? batch * packed : 0);
    for (size_t left = src.bytes / stride; left > 0;) {
        const size_t rows = std::min(batch, left);
        left -= rows;
        if (std::fread(input.data(), stride, rows, in) != rows) {
            throw std::runtime_error("Truncated tensor or input read error");
        }
        if (!convert) {
            write_bytes(out, input, rows);
            continue;
        }
        const auto decode = ggml_get_type_traits(src.type)->to_float;
        const size_t threads = std::min<size_t>(rows, std::max(1u, std::thread::hardware_concurrency()));
        std::vector<std::future<void>> jobs;
        for (size_t i = 0; i < threads; ++i) {
            const size_t start = rows * i / threads;
            const size_t count = rows * (i + 1) / threads - start;
            jobs.push_back(std::async(std::launch::async, [&, start, count] {
                const auto *x = input.data() + start * stride;
                auto *y = output.data() + start * packed;
                if (!ggml_validate_row_data(src.type, x, count * stride)) {
                    throw std::runtime_error("Invalid input quantization data");
                }
                std::vector<float> values(count * width);
                decode(x, values.data(), values.size());
                const size_t n = ggml_quantize_chunk(GGML_TYPE_Q4_K, values.data(), y, 0, count, width, nullptr);
                if (n != count * packed || !ggml_validate_row_data(GGML_TYPE_Q4_K, y, n)) {
                    throw std::runtime_error("Q4_K quantization failed");
                }
            }));
        }
        for (auto &job : jobs) job.get();
        write_bytes(out, output, rows * packed);
    }
}

void pack(const char *path, const std::string &dest, std::string_view level) {
    if (fs::exists(fs::symlink_status(dest))) {
        throw std::runtime_error("Output already exists. Choose a new path.");
    }
    File in(std::fopen(path, "rb"), std::fclose);
    if (!in) throw std::runtime_error("Cannot open input GGUF");
    gguf_context_ptr metadata(gguf_init_from_file_ptr(in.get(), {true, nullptr}));
    auto *ctx = metadata.get();
    if (!ctx) throw std::runtime_error("Invalid GGUF");
    const auto text = [ctx](const char *key) -> std::string {
        const auto id = gguf_find_key(ctx, key);
        return id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING ? gguf_get_val_str(ctx, id) : "";
    };
    const auto arch = text("general.architecture");
    if (arch != "qwen3vl" || gguf_find_key(ctx, "split.count") >= 0) {
        throw std::runtime_error("Expected a single-file Qwen3-VL GGUF");
    }
    const auto head = gguf_find_tensor(ctx, "output.weight") < 0 ? "token_embd.weight" : "output.weight";

    // Changing a type recalculates subsequent GGUF offsets. Keep the source layout first.
    std::vector<Source> sources;
    const auto count = gguf_get_n_tensors(ctx);
    for (int64_t i = 0; i < count; ++i) {
        sources.push_back({gguf_get_data_offset(ctx) + gguf_get_tensor_offset(ctx, i), gguf_get_tensor_size(ctx, i),
                           gguf_get_tensor_type(ctx, i)});
    }
    size_t changed = 0, savings = 0;
    for (int64_t i = 0; i < count; ++i) {
        const auto type = sources[i].type;
        if (type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q5_K) continue;
        const std::string_view name = gguf_get_tensor_name(ctx, i);
        if (level != "all" && name != head && !(level == "down" && name.ends_with(".ffn_down.weight"))) continue;
        gguf_set_tensor_type(ctx, name.data(), GGML_TYPE_Q4_K);
        savings += sources[i].bytes - gguf_get_tensor_size(ctx, i);
        ++changed;
    }
    if (!changed) throw std::runtime_error("No matching Q5_K or Q6_K tensors");
    const auto name = text("general.name") + " (lossy Q4_K repack, " + std::string(level) + ")";
    gguf_set_val_str(ctx, "general.name", name.c_str());
    gguf_set_val_str(ctx, "qvl.pack.level", level.data());
    // GGUF file types MOSTLY_Q4_K_S (14) and MOSTLY_Q4_K_M (15).
    gguf_set_val_u32(ctx, "general.file_type", level == "all" ? 14 : 15);
    std::fprintf(stderr, "Lossy repack of %zu tensors, saving %.1f MiB of weights\n", changed, savings / 1048576.0);

    // Exclusive staging and a no-replace hard link keep incomplete files out of the final path.
    const auto tmp = dest + ".part";
    File out(std::fopen(tmp.c_str(), "wbx"), std::fclose);
    if (!out) throw std::runtime_error("Cannot create " + tmp + " exclusively");
    try {
        if (!gguf_write_to_file_ptr(ctx, out.get(), true)) throw std::runtime_error("Cannot write header");
        const Bytes padding(gguf_get_alignment(ctx));
        for (int64_t i = 0; i < count; ++i) {
            const auto width = gguf_get_tensor_ne(ctx, i)[0];
            const bool convert = sources[i].type != gguf_get_tensor_type(ctx, i);
            if (convert) std::fprintf(stderr, "Repacking %s\n", gguf_get_tensor_name(ctx, i));
            stream_tensor(in.get(), out.get(), sources[i], width, convert);
            const size_t size = gguf_get_tensor_size(ctx, i);
            write_bytes(out.get(), padding, (padding.size() - size % padding.size()) % padding.size());
        }
        if (std::fclose(out.release()) != 0) throw std::runtime_error("Failed to finalize output");
        fs::create_hard_link(tmp, dest);
    } catch (...) {
        out.reset();
        std::remove(tmp.c_str());
        throw;
    }
    std::remove(tmp.c_str());
    std::fprintf(stderr, "Wrote %s\n", dest.c_str());
}
} // namespace

int main(int argc, char **argv) try {
    const bool first = argc == 5 && std::string_view(argv[1]) == "--level";
    const std::string_view level = first                                                 ? argv[2]
                                   : argc == 5 && std::string_view(argv[3]) == "--level" ? argv[4]
                                                                                         : "";
    if (level != "head" && level != "down" && level != "all") {
        std::fprintf(stderr, "Usage: qvl-pack INPUT.gguf OUTPUT.gguf --level head|down|all\n");
        return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 2;
    }
    pack(argv[first ? 3 : 1], argv[first ? 4 : 2], level);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "qvl-pack: %s\n", e.what());
    return 1;
}
