# Qwen3-VL-4B-Instruct CUDA runner

The default model is [Unsloth Qwen3-VL-4B-Instruct Q4_K_M](https://huggingface.co/unsloth/Qwen3-VL-4B-Instruct-GGUF/tree/main). The `qvl` executable runs one text or image prompt at a time with greedy decoding on a shared GPU. It uses a custom C++20 and CUDA forward pass in [src/engine.cpp](src/engine.cpp). For [image prompts](#image-prompts), add the matching F16 projector. See [the architecture guide](docs/architecture.md) for the model dimensions, image processing and CUDA kernels.

On a shared **RTX 5060 8 GB**, qvl decoded at **200.98 tokens/s** while extracting a newspaper headline into JSON. The model read all six words and their positions correctly in each run. Here are median decode rates from five complete responses per mode with the original Q4_K_M weights and `--kv 8`.

| Workload | Without drafting | With `--draft 7` |
|---|---:|---:|
| Headline from an image | 136.62 | 200.98 |
| Ten JSON records | 141.06 | 202.78 |
| Exact Python rename | 142.08 | 404.74 |

These rates exclude model loading, image encoding and prefill. Drafting helps when the output reuses token patterns. It can change answers, so it is off by default. On ordinary prose the runner reached 139.28 tokens/s without drafting and 142.24 with it. A drafted coding test with INT4 cache fell into a repetition loop. Use `--kv 8` for drafting.

On a shared 512-token coding prompt, Ollama with partial GPU offload measured 23.49 tokens/s by its own counter. Fully GPU-resident llama.cpp measured 122.57 and qvl measured 138.26 with FP16 cache and no drafting in the same comparison. Upstream `llama-bench` measured 125.79 on synthetic input.

See [benchmarks and reproduction](docs/performance.md), [optimization experiments](docs/experiments.md) and [individual trials](docs/measurements.csv).

## Run

From the repository root, after building and downloading the model, run

```sh
./build/bin/qvl -f tests/prompts/stations.txt --kv 8 --draft 7 -c 2048 -n 1024
./build/bin/qvl -p 'Explain why a sunset looks red.' -n 128
./build/bin/qvl -f my-long-prompt.txt -n 256
printf 'The capital of France is' | ./build/bin/qvl --raw -n 8
```

The default is a single user message using the Instruct chat template. `--raw` completes plain text. Generated text goes to stdout and diagnostics go to stderr. See `./build/bin/qvl --help` for all options.

## Download

Use the Hugging Face CLI to download only the text model, about 2.5 GB. The model and any repacked weights stay in the ignored `models/` directory.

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

- `--vram-headroom` targets 640 MiB of free VRAM by default. The runner can stream down-projection rows from RAM, offload output pages and split the vocabulary projection with eight CPU threads. `--gpu-head` keeps that computation on the GPU. Placement and rounding can affect near-tied predictions. The runner can exit if it cannot reclaim enough memory for the reserve.
- The context starts at 4,096 tokens and grows to fit the prompt and output. `--ctx` sets a fixed capacity up to 262,144. The runner allocates the entire cache up front. Large contexts can push weights and cache layers into RAM. The table shows the combined cache size across all 36 layers, excluding weights and scratch space.
- `--kv 4` is the default. Use `--kv 8` to reduce quantization error or `--kv 16` for FP16.
- `--draft 7` proposes continuations from previously seen text and checks up to seven tokens in one pass. Rejected proposals rewind the cache position. This works best on repeated text. New prose may slow down. Batched arithmetic can round differently, so drafting can change the output. It is off by default.

| Context capacity | INT4 KV | INT8 KV | FP16 KV |
|---:|---:|---:|---:|
| 4,096 | 162 MiB | 306 MiB | 576 MiB |
| 32,768 | 1,296 MiB | 2,448 MiB | 4,608 MiB |
| 65,536 | 2,592 MiB | 4,896 MiB | 9,216 MiB |

The decode path uses CUDA Graphs, K-quant matrix-vector kernels, fused gate/up/SwiGLU, grouped-query attention and GPU argmax. Longer prompts use tiled dequantization and Tensor Core GEMM.

### Optional compact copy

`--compact` selects a separate lossy 4B repack. The packer refuses to overwrite an existing file and leaves the input unchanged. Requantizing can change answers. The `head` level changes both the input embeddings and output projection because the weights are shared. The `down` level also converts eligible FFN down projections. The `all` level converts all Q5_K and Q6_K tensors to Q4_K.

```sh
./build/bin/qvl-pack models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf models/qwen3-vl-4b-compact.gguf --level all
./build/bin/qvl --compact -p 'Write a small CSV reader in Python.' -n 256
```

## Check correctness and speed

```sh
python3 tests/integration.py
python3 tests/long_context.py
python3 tests/workloads.py --repeats 5
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 129 --kv 8 --draft 7 --bench 5
./build/bin/qvl -p 'Compute the Fibonacci sequence in C++ and print it.' -c 2048 --depth 512 -n 129 --bench 3
```

For a matched 512-token coding prompt, build the comparison target and run the benchmark. It uses qvl, the pinned llama.cpp library and the local Ollama tag `qwen3-vl:4b-instruct-q4_K_M`. The script skips a busy Ollama server. Use `--skip-ollama` if the service is unavailable.

```sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --kv 16 --repeats 5
```

The CUDA tests exercise attention and packed projections. The integration test checks the Instruct template, raw token IDs, a repeated continuation and draft rejection. It also compares logits when `qvl-ref` is available. The long test asks for one fact embedded in a large archive. These are smoke tests. Retrieval at the maximum context has not been evaluated.

For manual comparisons, save prompt IDs and FP32 logits with `--ids` and `--logits`. Pass the IDs to qvl-ref and compare both rows with `python3 tools/compare.py reference.f32 actual.f32`. Use `--kv 16` for a closer comparison with the CPU reference.

`--bench` warms up, resets model state between runs and generates a fixed number of tokens even after an end marker. `--depth` truncates or cycles the tokenized input to the requested length. Prefill includes the first prediction. Decode excludes that first token, so `-n 129` measures 128 more tokens. Times exclude model loading and tokenization.
