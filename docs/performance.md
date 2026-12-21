# RTX 5060 benchmark and experiment log

Measured on 21 December 2026 on a shared 8 GB GeForce RTX 5060 (SM 120, 145 W limit), Ryzen 7 5700X, Linux and CUDA 13.5. About 4 GiB of VRAM was free before most runs. GPU clocks and desktop activity varied. The [per-run CSV](measurements.csv) includes the comparison runs, parameter sweeps and experimental kernels. The five Ollama responses appear under two timing conventions. Blank cells indicate metrics the harness did not collect. All rates below are tokens per second. Tables use medians unless marked otherwise.

## Final runner

The combined [lookup and projection changes](experiments.md) are in `b0f7106`. The two-token suffix index finds more opportunities to verify short sequences. The CUDA path now fuses RMS normalization with packing for all eight verification widths.

### Complete responses

Each cell is a median of five separate invocations, using the **original Q4_K_M** and `--kv 8`. The runner streamed the full response to a pipe and stopped at the model’s end marker. All runs include the first use of decode graphs. The timer starts after the first token and includes checking for the end marker. The token counts exclude that marker.

| Task | Input tokens | Timed tokens | Draft off | Draft 7 | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| [Headline from an image](../tests/prompts/headline.txt) | 393 | 115 | 136.62 | **200.98** | 43 / 72 |
| [Weather station JSON](../tests/prompts/stations.txt) | 69 | 577 / 578 | 141.06 | **202.78** | 217 / 446 |
| [Rename in Python](../tests/prompts/rename.txt) | 283 | 242 | 142.08 | **404.74** | 184 / 222 |

- **Headline.** The model returned each word and its one-based position as JSON. All ten outputs matched the six words in the image, their original capitalization and order. The drafted runs ranged from 194.95 to 201.64. They used a 4,096-token context. Median setup was 1.57 seconds including 634 ms for image encoding. Median prefill including the first prediction took 269 ms. Decoding the remaining 115 tokens took about 572 ms. The rate describes generation after prefill.
- **Stations.** All responses parsed as arrays of ten distinct cities with the requested fields and numeric coordinates and elevations. Drafting changed some values. The test checks format and coordinate ranges. It does not establish whether the station data is accurate.
- **Rename.** Every response matched the source with just the requested identifier replacement, byte for byte. The two text tasks used a 2,048-token context.

The [test driver](../tests/workloads.py) checks each answer. The image task uses a newspaper fixture from the pinned llama.cpp source tree. Its expected words are only in the validator.

```sh
python3 tests/workloads.py --task headline --repeats 5
python3 tests/workloads.py --repeats 5
```

### General generation and failure cases

These results explain why drafting remains opt-in. The same 512-token coding prompt and 128 timed predictions gave these medians across five warm runs on the final build.

| Cache | Draft off | Draft 7 | Accepted / proposed |
|---|---:|---:|---:|
| INT4 | 136.56 | 199.28 | 45 / 55 |
| INT8 | 135.33 | 167.53 | 23 / 28 |
| FP16 | 135.95 | 167.89 | 23 / 28 |

**The INT4 drafted coding result failed a quality check.** A normal, visible 129-token generation repeated a wrong formula in C++ comments. Three such runs measured 197.46 median. Extending to 513 tokens confirmed that it was looping. The 385.42 rate in that diagnostic is unusable. The INT8 and FP16 versions progressed into the implementation at 152.73 and 153.22 in the longer check. The generated code was not validated as a working program. The optional compact weights measured 149.52 with INT4 without drafting and 178.73 with INT8 and drafting in the short benchmark.

In a separate photosynthesis explanation, only 5 of 33 proposals were accepted. Over three 256-token runs the median was 139.28 without drafting and 142.24 with it. For unstructured newspaper transcription with the default INT4 cache, five warm runs measured 136.73. Three normal drafted runs measured 136.80 with 0 of 1 proposals accepted. The 325 image rows advanced the rotary position by 25. Both examples show why 180 tokens/s is workload-dependent.

```sh
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 129 --kv 8 --draft 7 --bench 5
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 513 --kv 8 --draft 7
./build/bin/qvl -p 'Write a detailed explanation of the process of photosynthesis. Include light-dependent and light-independent reactions, the structure of chloroplasts and the role of the Calvin cycle.' -c 2048 -n 257 --draft 7 --bench 3
```

For the transcription test, pass the fixture `tools/mtmd/tests/test-1-positive.png` from the pinned dependency to `--image` with `-p 'Transcribe all the visible text on this newspaper page.' -n 129`. Use `--bench 5` for the non-drafted measurement or `--draft 7` for the normal run.

## Same prompt, three engines

The [coding prompt](../tests/prompts/fibonacci.txt) asks for a new C++ implementation. Each engine received the same one-turn chat template. The two local GGUF tokenizers agreed on all 512 input IDs. The Ollama API received the rendered text in raw mode. All three used greedy prediction, one sequence, 2,048 context, a 512-token batch and five measured runs. The first prediction belongs to prefill. Decode measures the following 128 predictions. Load time is excluded.

| Engine and cache | Prefill | Decode |
|---|---:|---:|
| Ollama 0.40.21, automatic placement, FP16 | 2,265.28 | 23.30 |
| llama.cpp, Q4_0 | 5,429.0 | 116.89 |
| llama.cpp, FP16 | 5,703.2 | 122.57 |
| qvl, default INT4 | 3,118.2 | 137.63 |
| qvl, FP16 | 3,132.4 | 138.26 |
| qvl, optional compact weights, INT4 | 3,086.0 | 149.78 |

These are the original comparison runs, before the final draft tuning. qvl decoded about 13% faster than llama.cpp with FP16 cache. llama.cpp processed the input substantially faster. All qvl and llama.cpp rows in this table kept the decoder weights on the GPU. The four-bit cache formats differ.

- **Ollama** used the installed `qwen3-vl:4b-instruct-q4_K_M` tag, digest beginning `84f7ed8042fa`. It uses a different GGUF and loaded a projector. The service placed 24 or 25 of 37 layers on the GPU. Its own `eval_count / eval_duration` was 23.49 for 129 tokens. We also report 128 divided by the same duration to approximate the other timers. The API does not provide identical timing boundaries. A disjoint warm-up and release between trials prevented prefix reuse. The first attempt with a cycled prompt stopped after 16 tokens and later reused 511 cached tokens. We discarded those short runs.
- **llama.cpp** used unmodified [revision 8ea3a8c](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3), all 37 layers on CUDA, Flash Attention and GPU greedy sampling. The [small driver](../tools/llama_ids.cpp) passes qvl’s exact input IDs and clears the cache between runs. Both local engines used the original Unsloth Q4_K_M unless labeled compact. Their fixed-length tests continue past an end marker. The matched llama.cpp runs had no early end marker.
- **qvl** uses CUDA Graphs and no drafting by default. Its weights occupy 2,375.9 MiB on the device, plus the cache and scratch space. The optional `--level all` repack requantized 37 tensors, reducing that to 2,158.5 MiB. It can change answers. There is no broad quality evaluation of this repack.

Run the [comparison](../tools/benchmark.py) after building the project and downloading the weights as described in the [README](../README.md).

```sh
REFERENCE=1 ./build.sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --repeats 5 --kv 16
python3 tools/benchmark.py --repeats 5 --kv 4 --skip-ollama
```

### Stock llama-bench

We also ran upstream `llama-bench` directly with synthetic input, five repeats, 512 tokens already in context and 128 timed generation steps. It measured **125.79 median, 125.70 mean** with FP16 cache and **120.70 median, 120.59 mean** with Q4_0. This measures model evaluation under the upstream harness. Its inputs and sampling costs differ from the coding prompt.

```sh
for kv in f16 q4_0; do
    ./build/bin/llama-bench -m models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
        -ngl 99 -fa on -ctk "$kv" -ctv "$kv" -b 512 -ub 512 -p 0 -n 128 -d 512 -t 8 -r 5 -o json
done
```

## Why drafting matters

At 180 steps per second, reading 2,491,323,904 bytes of original weights once per step would require 448.44 GB/s. A 128-bit memory interface at 28 Gbit/s per pin gives about 448 GB/s of nominal peak bandwidth. This rough estimate ignores cache reuse, KV traffic, computation and scheduling. A single-token decode is close to the hardware limit at this target. Verifying several proposed tokens together spreads a weight read across multiple predictions. The benefit depends on how many proposals the full model accepts.
