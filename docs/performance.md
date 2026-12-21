# RTX 5060 benchmark and experiment log

Measured on 21 December 2026 on a shared 8 GB GeForce RTX 5060 (SM 120, 145 W limit), Ryzen 7 5700X, Linux and CUDA 13.5. About 4 GiB of VRAM was free before most runs. GPU clocks and desktop activity varied. The [per-run CSV](measurements.csv) includes the comparison runs, parameter sweeps and experimental kernels. The five Ollama responses appear under two timing conventions. Blank cells indicate metrics the harness did not collect. All rates below are tokens per second. Tables use medians unless marked otherwise.

The [Python worker benchmarks](worker-performance.md) cover process reuse, text and image latency, constrained JSON, creative sampling, cancellation and memory pressure. They include [per-request results](worker-measurements.csv) for 1,024- and 2,048-token contexts. The one-shot CLI comparisons below use their own timing conventions.

See the [context growth benchmarks](overflow.md) for requests that exceed the initial KV allocation, including repeated CPU offload tests and the optional predictor fallback.

## Adaptive generation on the original model

**All six median decode rates exceeded 180 tokens/s.** The slowest median was 189.93 on an explanation of how the ocean affects inland weather. Of the 18 accelerated trials, 17 exceeded 180. One rename run slowed down during both prefill and decode. That run is included. The test did not log its weight placement, so the exact cause is unknown.

| Task | Input | Timed output | Greedy median | Fast median | Fast range | Second choices used / forks |
|---|---:|---:|---:|---:|---:|---:|
| [Weather explanation](../tests/prompts/prose.txt) | 36 | 256 | 145.41 | **189.93** | 187.97–190.63 | 23 / 119 |
| [Python file search](../tests/prompts/code.txt) | 38 | 256 | 144.93 | **252.57** | 245.63–253.20 | 10 / 41 |
| [C++ Fibonacci](../tests/prompts/fibonacci.txt) | 512 | 128 | 140.96 | **218.98** | 218.93–220.44 | 9 / 35 |
| [Station JSON](../tests/prompts/stations.txt) | 69 | 578 | 143.54 | **233.82** | 233.02–233.88 | 12 / 98 |
| [Python rename](../tests/prompts/rename.txt) | 283 | 242 | 143.13 | **415.05** | 46.81–415.06 | 0 / 1 |
| [Newspaper image](../tests/prompts/headline.txt) | 393 | 115 | 139.99 | **203.77** | 201.44–250.94 | 1 / 6 |

Run the following from the repository root with the helper and image projector installed.

```sh
python3 tests/workloads.py --fast --repeats 3
```

The harness starts a new process for each trial and compares stdout byte for byte. The first three tasks use fixed prefixes. The others run to the model's stop marker and validate the requested edit, schema or headline. All 36 outputs matched their task’s first greedy answer. One additional run per task also matched the saved outputs from `7f8d5f9`, before the predictor and attention changes. These tests check preservation of the original model’s behavior. They do not assess the factual accuracy of the prose or compile the generated programs.

Both modes used the same prompt processing, context sized to the request and 320 MiB desktop reserve. The default reserve without `--fast` is 640 MiB. The image includes 325 visual positions. Decode excludes startup, image encoding, prefill and the first token. It includes proposal generation, rejected work, graph setup, verification and output. The counter counts only tokens from the target. In a longer, separate check, 1,025 C++ tokens matched byte for byte. The 1,024 timed tokens ran at 136.46 greedy and 221.08 fast with context 1,536 and the two modes’ default reserves.

### Final binary and memory pressure

After switching the helper’s file check to OpenSSL, we checked the six responses again against the original binary. All six matched. Their first fast runs ranged from 187.79 to 414.00 tokens/s. The weather test also matched with a three-row batch and graphs disabled, a fixed chain of seven guesses, and forced offload. With 1,024 MiB reserved, 478.6 MiB of weights moved to host memory and weather generation fell to 41.77 tokens/s.

Two more rename trials reached 415.81 and 106.00 tokens/s. The slower one began with 741.1 MiB of weights in system RAM. Check the `mapped` figure on stderr when investigating a slowdown. `--fast` leaves 320 MiB free by default and `--reserve` overrides it. The desktop’s actual demand can change between or during requests.

### Same prompt across engines

The fixed-context comparison uses the same 512-token C++ prompt and 128 timed decode tokens, batch 512 and context 2,048. The two qvl modes use a 320 MiB reserve. Each column is a separate round. The runner’s weight placement changes as other programs use GPU memory.

| Engine | Round 1 (5 runs) | Round 2 (5 runs) | Final build (3 runs) |
|---|---:|---:|---:|
| qvl greedy | 139.52 | 140.22 | 135.59 |
| qvl `--fast` | **221.67** | 103.13 | **222.38** |
| Stock llama.cpp library, FP16 KV | 123.34 | 124.07 | 123.65 |
| Ollama, own counter | — | — | 19.57 |

In the first and final rounds both qvl modes kept all decoder weights on the GPU. In the second, fast mode moved 235.8 MiB to system RAM and was slower than greedy. The extra context alone takes about 198 MiB more target KV than this prompt needs. The final Ollama run used its own GGUF tag and partial GPU placement. Its counter includes 129 predictions. Dividing 128 by the same duration gives 19.42 tokens/s. The [earlier five-run Ollama baseline](#earlier-three-engine-baseline) measured **23.49** by Ollama’s counter, or **23.30** normalized to 128 tokens. For upstream `llama-bench` results see [the stock benchmark](#stock-llama-bench).

```sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --fast --repeats 3
```

Add `--skip-ollama` to run without the local Ollama server. The [CSV](measurements.csv) labels the ordinary output comparisons `Adaptive comparison`, the fixed-context rounds `Adaptive pilot`, `Adaptive matched` and `Final engines`, and the long check `Long C++ output`. The CSV also includes the checks against the old binary under `Compatibility` and `Final loader check`. The [tuning notes](experiments.md) cover the helper, thresholds, GPU kernels and memory pressure.

## Earlier FP16 results with history lookup

The baseline for output comparisons is ordinary qvl greedy decoding using the downloaded Unsloth Q4_K_M weights, the F16 projector for images and the same prefill settings. Drafting uses matching projection and attention reductions. For the three validated workloads we checked every response against the complete undrafted bytes. See [architecture](architecture.md) and [the reason for each change](experiments.md).

### Validated responses

| Task | Input | Timed output | Draft off | Draft 7 | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| [Image headline](../tests/prompts/headline.txt) | 393 | 115 | 139.25 | **194.67** | 43 / 72 |
| [Weather station JSON](../tests/prompts/stations.txt) | 69 | 578 | 140.82 | **192.54** | 217 / 448 |
| [Python rename](../tests/prompts/rename.txt) | 283 | 242 | 139.95 | **360.28** | 184 / 222 |

Each cell represents five separate invocations. All 30 responses passed. The test checks every headline word, its capitalization and position. It checks the JSON field types and ten different cities, without verifying the underlying weather data. The edit must match a literal identifier substitution down to the last byte. The runner stopped on the model’s end marker. Decode starts after the first prediction, includes graph setup and ends after the stop check. It excludes model loading, image encoding and prefill. The 393-token image prompt includes 325 visual rows. The image task used a context of 4,096 and the text tasks used 2,048.

```sh
python3 tests/workloads.py --task headline --repeats 5
python3 tests/workloads.py --repeats 5
```

The 27,349-token retrieval test also passed with FP16 KV. It took 75.43 seconds to process the prompt when the cache occupied 3,848.1 MiB and part of the model and cache had to move through RAM. See [the long-context trials](experiments.md#fp16-under-vram-pressure) for the effect of staging.

### General generation

On the 512-token [coding prompt](../tests/prompts/fibonacci.txt), the updated `tools/benchmark.py --skip-ollama --repeats 5` comparison gave the following medians. Both engines used fully GPU-resident weights, FP16 KV and no speculation. The `FP16 matched` and `FP16 complete` groups in the CSV identify those earlier measurements.

| Engine | Prefill | Decode |
|---|---:|---:|
| qvl | 3,122.6 | 139.19 |
| llama.cpp | 5,630.0 | 123.56 |

An additional normal generation with 1,024 output tokens produced identical bytes with and without drafting. At 145.07 tokens/s with drafting it remained below 180. It did not repeat the earlier comment loop. This is an output-equivalence check. It does not establish that the generated C++ is correct.

### Limits of the comparison

The published Q4_K_M already contains quantized weights. FP16 KV preserves the reference cache precision. The decoder still uses its normal Q8_1 transient activations and FP16 matrix tiles for large prompts. Equality with qvl greedy decoding does not guarantee identical floating-point results across GPU architectures, prefill settings, llama.cpp or an unquantized checkpoint.

With `qvl-ref` running llama.cpp on the CPU, the most likely next token matched for all four text prompts checked. The following are comparisons of one 151,936-value logit row per prompt. KL measures the divergence from the reference distribution to the runner's distribution. Zero would mean identical probabilities.

| Prompt | Top token ID in both | Logit cosine | KL |
|---|---:|---:|---:|
| Raw fox continuation, 44 tokens | 34208 | 0.99114 | 0.00000619 |
| Coding | 8420 | 0.99871 | 0.01254 |
| Python rename | 1499 | 0.99929 | 0.00000000404 |
| Weather stations | 9640 | 0.99924 | 0.000379 |

To reproduce the raw comparison run `python3 tests/integration.py` with `qvl-ref` installed. For the other rows choose a fixture from `tests/prompts` and save the same IDs for both engines.

```sh
scratch=$(mktemp -d)
./build/bin/qvl -f tests/prompts/fibonacci.txt -c 2048 -n 1 \
    --ids "$scratch/input.ids" --logits "$scratch/qvl.f32"
./build/bin/qvl-ref models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf "$scratch/input.ids" "$scratch/ref.f32" 0
python3 tools/compare.py "$scratch/ref.f32" "$scratch/qvl.f32"
```

Forcing 586 MiB of weight offload with a larger desktop reserve preserved every bit of the prompt logit row and generated response on a 21-token prompt. A separate comparison at 32,768 context with 128-token prompt chunks also returned identical logits and response bytes before and after staging offloaded KV rows. After preserving GEMM dimensions across split weights, the 2,048-token resident configuration and a 32,768-token configuration with over 2 GiB of weights in RAM also matched byte for byte on the 512-token coding prompt. These checks cover the tested prompts and backend on this machine.

```sh
scratch=$(mktemp -d)
for ctx in 2048 32768; do
    ./build/bin/qvl -f tests/prompts/fibonacci.txt --batch 128 --draft 7 -n 17 -c "$ctx" \
        --logits "$scratch/$ctx.f32" > "$scratch/$ctx.txt"
done
cmp "$scratch/2048.f32" "$scratch/32768.f32"
cmp "$scratch/2048.txt" "$scratch/32768.txt"
```

The amount of offload depends on available VRAM. The two configurations can both fit on a larger card.

## Earlier three-engine baseline

The [coding prompt](../tests/prompts/fibonacci.txt) asks for a new C++ implementation. Each engine received the same one-turn chat template. The two local GGUF tokenizers agreed on all 512 input IDs. The Ollama API received the rendered text in raw mode. All three used greedy prediction, one sequence, 2,048 context, a 512-token batch and five measured runs. The first prediction belongs to prefill. Decode measures the following 128 predictions. Load time is excluded.

| Engine and cache | Prefill | Decode |
|---|---:|---:|
| Ollama 0.40.21, automatic placement, FP16 | 2,265.28 | 23.30 |
| llama.cpp, Q4_0 | 5,429.0 | 116.89 |
| llama.cpp, FP16 | 5,703.2 | 122.57 |
| qvl, earlier INT4 | 3,118.2 | 137.63 |
| qvl, FP16 | 3,132.4 | 138.26 |
| qvl, earlier compact weights, INT4 | 3,086.0 | 149.78 |

These are the original comparison runs before the FP16-only changes. The reduced-precision and compact rows are historical. qvl decoded about 13% faster than llama.cpp with FP16 cache. llama.cpp processed the input substantially faster. All qvl and llama.cpp rows in this table kept the decoder weights on the GPU. The four-bit cache formats differ.

- **Ollama** used the installed `qwen3-vl:4b-instruct-q4_K_M` tag, digest beginning `84f7ed8042fa`. It uses a different GGUF and loaded a projector. The service placed 24 or 25 of 37 layers on the GPU. Its own `eval_count / eval_duration` was 23.49 for 129 tokens. We also report 128 divided by the same duration to approximate the other timers. The API does not provide identical timing boundaries. A disjoint warm-up and release between trials prevented prefix reuse. The first attempt with a cycled prompt stopped after 16 tokens and later reused 511 cached tokens. We discarded those short runs.
- **llama.cpp** used unmodified [revision 8ea3a8c](https://github.com/ggml-org/llama.cpp/tree/8ea3a8cca4b68d767486c86d16d291d6884ffcd3), all 37 layers on CUDA, Flash Attention and GPU greedy sampling. The [small driver](../tools/llama_ids.cpp) passes qvl’s exact input IDs and clears the cache between runs. Both local engines used the original Unsloth Q4_K_M unless labeled compact. Their fixed-length tests continue past an end marker. The matched llama.cpp runs had no early end marker.
- **qvl** uses CUDA Graphs and no drafting by default. Its weights occupy 2,375.9 MiB on the device, plus the cache and scratch space. The retired `--level all` repack requantized 37 tensors, reducing that to 2,158.5 MiB. It can change answers. There is no broad quality evaluation of this repack.

Run the [comparison](../tools/benchmark.py) after building the project and downloading the weights as described in the [README](../README.md).

```sh
REFERENCE=1 ./build.sh
cmake --build build --target qvl-llama-bench
python3 tools/benchmark.py --repeats 5 --kv 16
```

### Stock llama-bench

We also ran upstream `llama-bench` directly with synthetic input, five repeats, 512 tokens already in context and 128 timed generation steps. It measured **125.79 median, 125.70 mean** with FP16 cache and **120.70 median, 120.59 mean** with Q4_0. This measures model evaluation under the upstream harness. Its inputs and sampling costs differ from the coding prompt.

```sh
for kv in f16 q4_0; do
    ./build/bin/llama-bench -m models/Qwen3-VL-4B-Instruct-Q4_K_M.gguf \
        -ngl 99 -fa on -ctk "$kv" -ctv "$kv" -b 512 -ub 512 -p 0 -n 128 -d 512 -t 8 -r 5 -o json
done
```

## Historical results with reduced precision

The measurements below are retained to explain the tradeoffs. The runner no longer supports these modes. The earlier INT4 and INT8 responses could differ from greedy FP16 output.

The combined [lookup and projection changes](experiments.md) are in `b0f7106`. That revision used a two-token suffix index and fused RMS normalization with packing for all eight verification widths.

### Earlier complete responses

Each cell is a median of five separate invocations, using the **original Q4_K_M** and `--kv 8`. The runner streamed the full response to a pipe and stopped at the model’s end marker. All runs include the first use of decode graphs. The timer starts after the first token and includes checking for the end marker. The token counts exclude that marker.

| Task | Input tokens | Timed tokens | Draft off | Draft 7 | Accepted / proposed |
|---|---:|---:|---:|---:|---:|
| [Headline from an image](../tests/prompts/headline.txt) | 393 | 115 | 136.62 | **200.98** | 43 / 72 |
| [Weather station JSON](../tests/prompts/stations.txt) | 69 | 577 / 578 | 141.06 | **202.78** | 217 / 446 |
| [Rename in Python](../tests/prompts/rename.txt) | 283 | 242 | 142.08 | **404.74** | 184 / 222 |

- **Headline.** The model returned each word and its one-based position as JSON. All ten outputs matched the six words in the image, their original capitalization and order. The drafted runs ranged from 194.95 to 201.64. They used a 4,096-token context. Median setup was 1.57 seconds including 634 ms for image encoding. Median prefill including the first prediction took 269 ms. Decoding the remaining 115 tokens took about 572 ms. The rate describes generation after prefill.
- **Stations.** All responses parsed as arrays of ten distinct cities with the requested fields and numeric coordinates and elevations. Drafting changed some values. The test checks format and coordinate ranges. It does not establish whether the station data is accurate.
- **Rename.** Every response matched the source with just the requested identifier replacement, byte for byte. The two text tasks used a 2,048-token context.

The [test driver](../tests/workloads.py) now runs only FP16 and checks exact response parity. The image task uses a newspaper fixture from the pinned llama.cpp source tree. Its expected words are only in the validator.

### General generation and failure cases

These results explain why drafting remains opt-in. The same 512-token coding prompt and 128 timed predictions gave these medians across five warm runs on that earlier build.

| Cache | Draft off | Draft 7 | Accepted / proposed |
|---|---:|---:|---:|
| INT4 | 136.56 | 199.28 | 45 / 55 |
| INT8 | 135.33 | 167.53 | 23 / 28 |
| FP16 | 135.95 | 167.89 | 23 / 28 |

**The INT4 drafted coding result failed a quality check.** A normal, visible 129-token generation repeated a wrong formula in C++ comments. Three such runs measured 197.46 median. Extending to 513 tokens confirmed that it was looping. The 385.42 rate in that diagnostic is unusable. The INT8 and FP16 versions progressed into the implementation at 152.73 and 153.22 in the longer check. The generated code was not validated as a working program. The retired compact weights measured 149.52 with INT4 without drafting and 178.73 with INT8 and drafting in the short benchmark.

In a separate photosynthesis explanation, only 5 of 33 proposals were accepted. Over three 256-token runs the median was 139.28 without drafting and 142.24 with it. For unstructured newspaper transcription with the default INT4 cache, five warm runs measured 136.73. Three normal drafted runs measured 136.80 with 0 of 1 proposals accepted. The 325 image rows advanced the rotary position by 25. Both examples show why 180 tokens/s is workload-dependent.

## Why drafting matters

At 180 steps per second, reading 2,491,323,904 bytes of original weights once per step would require 448.44 GB/s. A 128-bit memory interface at 28 Gbit/s per pin gives about 448 GB/s of nominal peak bandwidth. This rough estimate ignores cache reuse, KV traffic, computation and scheduling. A single-token decode is close to the hardware limit at this target. Verifying several proposed tokens together spreads a weight read across multiple predictions. The benefit depends on how many proposals the full model accepts.
