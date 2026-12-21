# Qwen3-VL-4B-Instruct CUDA runner

`qvl` runs one text or image prompt at a time on a CUDA GPU. It uses [Unsloth Qwen3-VL-4B-Instruct Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/tree/main), the matching F16 vision projector and an FP16 key/value cache. The runner loads the published GGUF directly. It rejects lossy repacks and reduced-precision cache settings.

**Use `--fast` for verified generation.** A [small EAGLE-3 helper](https://huggingface.co/taobao-mnn/Qwen3-VL-4B-Instruct-Eagle3) suggests possible next tokens. Qwen checks them together and chooses every token that reaches the output. When the helper is unsure, Qwen can check two alternatives at the same position. Long repeated passages can be copied from earlier text and verified in one pass.

On a shared **RTX 5060 8 GB**, all six tasks had median decode rates above 180 tokens/s. Each cell below is the median of three separate runs. All 18 accelerated outputs matched the ordinary greedy output byte for byte. The first three tests compare prefixes. The last three also validate the complete requested result.

| Task | Greedy | `--fast` |
|---|---:|---:|
| Weather explanation, 256 timed tokens | 145.41 | **189.93** |
| New Python program, 256 timed tokens | 144.93 | **252.57** |
| C++ Fibonacci program, 128 timed tokens | 140.96 | **218.98** |
| Newspaper headline from an image as JSON | 139.99 | **203.77** |
| Ten JSON records | 143.54 | **233.82** |
| Exact Python rename | 143.13 | **415.05** |

On the [same fixed-context C++ benchmark](docs/performance.md#same-prompt-across-engines), the final three-run medians were **222.38** for fast mode, **135.59** for ordinary qvl, **123.65** for llama.cpp and **19.57** for Ollama. Ollama used its installed tag, partial GPU placement and its own timing counter.

These are single-stream generation speeds. Loading, image encoding and prompt processing take additional time. A 1,025-token C++ output also matched exactly, with 221.08 tokens/s over the 1,024 timed tokens. Speeds vary with the prompt and available GPU memory. One of the three fast rename runs slowed to 46.81 tokens/s. See [all measurements and engine baselines](docs/performance.md), [individual trials](docs/measurements.csv), [architecture](docs/architecture.md) and [what worked and what failed](docs/experiments.md).

## Run

After [downloading the weights](#download) and [building](#build-from-scratch), run from the repository root. The first command needs the optional helper.

```sh
./build/bin/qvl --fast -p 'Explain why a sunset looks red.' -n 256
./build/bin/qvl -f tests/prompts/stations.txt --draft 7 -c 2048 -n 1024
./build/bin/qvl -p 'Explain why a sunset looks red.' -n 128
./build/bin/qvl -f my-long-prompt.txt -n 256
printf 'The capital of France is' | ./build/bin/qvl --raw -n 8
```

The default is a single user message using the Instruct chat template. `--raw` completes plain text. Generated text goes to stdout and diagnostics go to stderr. See `./build/bin/qvl --help` for all options.

## Repeated requests from Python

Use `./build/bin/qvl --stdio --fast` to keep the model loaded across independent text and image requests. The [Python client](tools/qvl_worker.py) starts the process for you and uses only the standard library. With the helper and [vision projector](#image-prompts) installed, run this from the repository root with your own `photo.jpg`.

```python
from tools.qvl_worker import Worker

with Worker("--fast") as worker:
    story = worker.generate("story", "Write a short sea story.", temperature=0.75, seed=42)
    photo = worker.generate("photo", "Describe the scene.", image="photo.jpg")
    for reply in (story, photo):
        print(reply["id"], reply["finish_reason"], reply["error"] or reply["text"])
```

Omit `--fast` to run without the helper. Each request starts with an empty conversation and KV history. The default temperature is zero. See the [JSON Lines protocol](docs/stdio.md) for constrained JSON, token counts, timings, cancellation and error handling.

On the shared RTX 5060, the warm worker returned complete answers **2.77× to 5.30× faster** than starting the CLI for each tested request. See the [worker benchmarks](docs/worker-performance.md) for latency and the [cache overflow measurements](docs/overflow.md) for speeds after the initial cache fills.

The worker grows its context automatically. The 3,072-row C++ test reached a median 131.33 decode tokens/s with a 512 MiB desktop reserve and 98.04 with a 608 MiB reserve. Throughput depends on available memory. `Worker("--fast")` starts at 1,024 rows. Larger requests use spare GPU memory and then system RAM, preserving the model's FP16 cache. For example, pass `max_tokens=1536` for up to 1,536 generated tokens. The worker keeps `max_tokens` as your stop limit.

## Download

Use the Hugging Face CLI to download only the text model, about 2.5 GB. The weights and projector stay in the ignored `models/` directory.

```sh
hf download unsloth/Qwen3-VL-4B-Instruct-GGUF Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
    --revision 00c00da0690c4b14b5539b02c4ea5d7c9102b35e --local-dir models
echo "d4dcd426bfba75752a312b266b80fec8136fbaca13c62d93b7ac41fa67f0492b  models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf" | sha256sum -c -
```

### Optional helper for fast mode

Download the [pinned predictor](https://huggingface.co/taobao-mnn/Qwen3-VL-4B-Instruct-Eagle3/tree/8b00f848c19ea6d1494bb329cf45836f8c09ef4c) once, about 437 MB. The runner checks its SHA-256 and tensor layout at load time. Only the helper’s candidate calculation uses the extra 8-bit weight packing. This leaves the Qwen model and image projector unchanged.

```sh
hf download taobao-mnn/Qwen3-VL-4B-Instruct-Eagle3 model.safetensors \
    --revision 8b00f848c19ea6d1494bb329cf45836f8c09ef4c --local-dir models/eagle3
echo "f02c6c694b065450e86beb35e3ac3c2e778c26cd5aadad01fb4eb347400af832  models/eagle3/model.safetensors" | sha256sum -c -
```

Without the helper, omit `--fast` for ordinary greedy generation or use `--draft 7` for history lookup. With a custom checkpoint location, use `--fast --eagle PATH`. The loader accepts only the pinned predictor.

## Build from scratch

The tested system used Linux, an RTX 5060, CUDA 13.5 with cuBLAS, GCC 15, CMake 3.28 or newer, Ninja, OpenMP and PCRE2 (8-bit). The build targets SM 120. CMake uses OpenSSL Crypto when available to speed up file verification. The bundled SHA-256 implementation works without it. The first configure downloads a SHA-256-pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3) for GGUF, CPU operations and CUDA quantization primitives. Its license is in [third_party/llama.cpp-LICENSE](third_party/llama.cpp-LICENSE).

```sh
./build.sh
ctest --test-dir build --output-on-failure
```

Set `JOBS=4` for a smaller build or `BUILD_DIR=build-clean` for a separate build directory. `REFERENCE=1 ./build.sh` also builds `qvl-ref` and `llama-bench`. The default build compiles the full upstream CUDA backend for image encoding. For a quicker build with CPU image encoding, run `BUILD_DIR=build-cpu-vision ./build.sh -DGGML_CUDA=OFF`. The language decoder always uses CUDA.

## Image prompts

Download the matching vision projector (about 836 MB). Pass one still image and a text prompt to the same runner.

```sh
hf download unsloth/Qwen3-VL-4B-Instruct-GGUF mmproj-F16.gguf \
    --revision 00c00da0690c4b14b5539b02c4ea5d7c9102b35e --local-dir models
echo "1b9f4e92f0fbda14d7d7b58baed86039b8a980fe503d9d6a9393f25c0028f1fc  models/mmproj-F16.gguf" | sha256sum -c -
./build/bin/qvl --fast --image photo.jpg -p 'Describe this picture.' -n 128
python3 tests/vision.py
python3 tests/workloads.py --task headline --repeats 5
```

The default projector path is `models/mmproj-F16.gguf`. Override it with `--mmproj PATH`. The one-shot CLI encodes the image with llama.cpp’s libmtmd and frees the projector before loading the decoder. The `image_encode` time includes projector setup. It is part of `load` and excluded from prefill and decode rates. Benchmark repetitions reuse the encoded image. The worker loads the projector on the first image and reuses it on the GPU when memory permits or on the CPU otherwise.

## Memory and performance

Qwen3-VL-4B-Instruct has 4.02 billion parameters in the language GGUF. Its 36 full-attention layers have 32 query heads and eight key/value heads. The image path adds three stages of DeepStack features from the F16 projector. The vocabulary projection shares weights with the input embedding table. The runner keeps a copy in RAM to dequantize just the selected input rows, and places the output projection on the GPU when space permits.

- `--fast` uses about 221 MiB of GPU memory for the helper’s matrices, plus a separate 4 KiB per token and temporary buffers. It targets 320 MiB of free VRAM. Ordinary mode targets 640 MiB. Use `--reserve N` or `--vram-headroom N` to set either target. When weights spill to RAM, qvl stages vocabulary rows on the GPU to keep the output arithmetic consistent. It exits if it cannot reclaim enough VRAM for the reserve.
- `--ctx` sets the initial cache size. The worker starts at 1,024 tokens with `--fast` and 2,048 otherwise. `--ctx-limit` sets a hard cap up to 262,144. To reserve more VRAM for other apps, `--kv-offload` keeps growth of the target cache in RAM. Long contexts can reduce throughput. The cache precision stays at FP16.
- `--draft 7` verifies up to seven proposed tokens per step. This helps most with repeated formatting and code edits. It is off by default. A mismatch retains only the verified prefix.

| Context capacity | FP16 cache across 36 layers |
|---:|---:|
| 4,096 | 576 MiB |
| 32,768 | 4,608 MiB |
| 65,536 | 9,216 MiB |
| 262,144 | 36,864 MiB |

These figures exclude weights, workspace and the image encoder. The maximum context is a model limit. Available memory can impose a smaller practical limit.

## Check correctness and speed

```sh
python3 tests/integration.py
python3 tests/stdio.py
python3 tests/stdio.py --fast
python3 tests/overflow.py --fast
python3 tests/long_context.py
python3 tests/workloads.py --repeats 5
python3 tests/workloads.py --fast --repeats 3
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 129 --draft 7 --bench 5
./build/bin/qvl -p 'Compute the Fibonacci sequence in C++ and print it.' -c 2048 --depth 512 -n 129 --bench 3
```

For a matched 512-token coding prompt, build the comparison target and run the benchmark. It uses qvl, the pinned llama.cpp library and the local Ollama tag `qwen3-vl:4b-instruct-q4_K_M`. The script skips a busy Ollama server. Use `--skip-ollama` if the service is unavailable.

```sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --fast --kv 16 --repeats 5
```

The `--fast` commands require the helper. The workload and worker tests also need the image projector. Use `tests/stdio.py --skip-vision` for text-only worker checks. The CUDA tests exercise attention and packed projections. The integration test checks the Instruct template, raw token IDs, a repeated continuation and draft rejection. It also compares logits when `qvl-ref` is available. The long test asks for one fact embedded in a large archive. These are smoke tests. Retrieval at the maximum context has not been evaluated.

For manual comparisons, save prompt IDs and FP32 logits with `--ids` and `--logits`. Pass the IDs to qvl-ref and compare both rows with `python3 tools/compare.py reference.f32 actual.f32`.

`--bench` warms up, resets model state between runs and generates a fixed number of tokens even after an end marker. `--depth` truncates or cycles the tokenized input to the requested length. Prefill includes the first prediction. Decode excludes that first token, so `-n 129` measures 128 more tokens. Times exclude model loading and tokenization.
