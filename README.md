# Qwen3-VL-4B-Instruct CUDA runner

The default model is [Unsloth Qwen3-VL-4B-Instruct Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/tree/main). The `qvl` executable runs one text or image prompt at a time with greedy decoding on a shared GPU. It uses a custom C++20 and CUDA forward pass in [src/engine.cpp](src/engine.cpp). For [image prompts](#image-prompts), add the matching F16 projector. See [the architecture guide](docs/architecture.md) for the model dimensions, image processing and CUDA kernels.

The runner uses the original GGUF and an **FP16 key/value cache**. The published Q4_K_M weights are already quantized. qvl does not requantize them. It rejects legacy compact copies and reduced-precision cache settings.

Drafting is optional. It reuses earlier token sequences as proposals, then verifies them with the same arithmetic as greedy decoding. The [workload tests](tests/workloads.py) require the entire response to match the undrafted bytes. Other engines, GPU builds and prefill settings can still produce different answers.

On a shared **RTX 5060 8 GB**, all 30 responses passed validation. Each result below is the median decode rate in tokens/s across five complete generations with the original Q4_K_M and FP16 cache.

| Workload | Greedy | Greedy with `--draft 7` |
|---|---:|---:|
| Headline from an image, returned as JSON | 139.25 | **194.67** |
| Ten JSON records | 140.82 | **192.54** |
| Exact Python rename | 139.95 | **360.28** |

Decode timing excludes model loading, image encoding and prompt processing. Repeated structures help drafting. Rates above 180 are workload-dependent. On a separate 512-token coding prompt, ordinary qvl reached 139.19 and llama.cpp reached 123.56 with FP16 cache. The previously measured Ollama tag reached 23.49 by its own counter with partial GPU offload.

See [current measurements and reproduction](docs/performance.md), [optimization history](docs/experiments.md) and [individual trials](docs/measurements.csv).

## Run

From the repository root, after building and downloading the model, run

```sh
./build/bin/qvl -f tests/prompts/stations.txt --draft 7 -c 2048 -n 1024
./build/bin/qvl -p 'Explain why a sunset looks red.' -n 128
./build/bin/qvl -f my-long-prompt.txt -n 256
printf 'The capital of France is' | ./build/bin/qvl --raw -n 8
```

The default is a single user message using the Instruct chat template. `--raw` completes plain text. Generated text goes to stdout and diagnostics go to stderr. See `./build/bin/qvl --help` for all options.

## Download

Use the Hugging Face CLI to download only the text model, about 2.5 GB. The weights and projector stay in the ignored `models/` directory.

```sh
hf download unsloth/Qwen3-VL-4B-Instruct-GGUF Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
    --revision 00c00da0690c4b14b5539b02c4ea5d7c9102b35e --local-dir models
echo "d4dcd426bfba75752a312b266b80fec8136fbaca13c62d93b7ac41fa67f0492b  models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf" | sha256sum -c -
```

## Build from scratch

The tested system used Linux, an RTX 5060, CUDA 13.5 with cuBLAS, GCC 15, CMake 3.28 or newer, Ninja, OpenMP and PCRE2 (8-bit). The build targets SM 120. The first configure downloads a SHA-256-pinned [llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3) for GGUF, CPU operations and CUDA quantization primitives. Its license is in [third_party/llama.cpp-LICENSE](third_party/llama.cpp-LICENSE).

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
./build/bin/qvl --image photo.jpg -p 'Describe this picture.' -n 128
python3 tests/vision.py
python3 tests/workloads.py --task headline --repeats 5
```

The default projector path is `models/mmproj-F16.gguf`. Override it with `--mmproj PATH`. The runner encodes the image with llama.cpp’s libmtmd and frees the projector before loading the decoder. The `image_encode` time includes projector setup. It is part of `load` and excluded from prefill and decode rates. Benchmark repetitions reuse the encoded image.

## Memory and performance

Qwen3-VL-4B-Instruct has 4.02 billion parameters in the language GGUF. Its 36 full-attention layers have 32 query heads and eight key/value heads. The image path adds three stages of DeepStack features from the F16 projector. The vocabulary projection shares weights with the input embedding table. The runner keeps a copy in RAM to dequantize just the selected input rows, and places the output projection on the GPU when space permits.

- `--vram-headroom` targets 640 MiB of free VRAM by default. When weights spill to RAM, qvl stages vocabulary rows on the GPU to keep the output arithmetic consistent. It exits if it cannot reclaim enough VRAM for the reserve.
- The context starts at 4,096 tokens and grows to fit the prompt and output. `--ctx` sets a fixed capacity up to 262,144. Long prompts can move entire cache layers to host RAM and reduce throughput. The cache precision stays at FP16. `--kv 16` is accepted for compatibility.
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
python3 tests/long_context.py
python3 tests/workloads.py --repeats 5
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 129 --draft 7 --bench 5
./build/bin/qvl -p 'Compute the Fibonacci sequence in C++ and print it.' -c 2048 --depth 512 -n 129 --bench 3
```

For a matched 512-token coding prompt, build the comparison target and run the benchmark. It uses qvl, the pinned llama.cpp library and the local Ollama tag `qwen3-vl:4b-instruct-q4_K_M`. The script skips a busy Ollama server. Use `--skip-ollama` if the service is unavailable.

```sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --kv 16 --repeats 5
```

The CUDA tests exercise attention and packed projections. The integration test checks the Instruct template, raw token IDs, a repeated continuation and draft rejection. It also compares logits when `qvl-ref` is available. The long test asks for one fact embedded in a large archive. These are smoke tests. Retrieval at the maximum context has not been evaluated.

For manual comparisons, save prompt IDs and FP32 logits with `--ids` and `--logits`. Pass the IDs to qvl-ref and compare both rows with `python3 tools/compare.py reference.f32 actual.f32`.

`--bench` warms up, resets model state between runs and generates a fixed number of tokens even after an end marker. `--depth` truncates or cycles the tokenized input to the requested length. Prefill includes the first prediction. Decode excludes that first token, so `-n 129` measures 128 more tokens. Times exclude model loading and tokenization.
