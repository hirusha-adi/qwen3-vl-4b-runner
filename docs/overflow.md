# Growing the FP16 cache beyond its initial size

The fast worker now starts at 1,024 rows and automatically allocates enough KV space for each independent request. On the shared 8 GB RTX 5060, **all 15 timed trials with forced RAM offload exceeded 100 decode tokens/s** for the five cases below. The slowest reached 130.49. This is a measurement on this machine. It does not guarantee a minimum for arbitrary context lengths, prompts or desktop load.

## Results

The table gives medians of three warm runs on 22 December 2026 and the slowest individual RAM result. All speed columns are decode tokens/s. The C++ prompts extend the sample input in the [Fibonacci case](../tests/prompts/fibonacci.txt). The writing prompt uses 54 records from the [archive test](../tests/long_context.py). Each input already filled or exceeded the initial 1,024 rows. Each trial generated a 257-token prefix. All 256 timed predictions came after the original capacity was reached.

| Workload | Input | Total KV rows | Pre-sized | Auto fast | Fast with RAM | KV in RAM | Slowest RAM run |
|---|---:|---:|---:|---:|---:|---:|---:|
| C++ | 1,024 | 1,280 | 132.59 | 187.01 | 187.55 | 45.0 MiB | 187.24 |
| C++ | 1,280 | 1,536 | 130.67 | 186.36 | 181.13 | 78.0 MiB | 181.00 |
| C++ | 1,792 | 2,048 | 126.39 | 183.74 | 130.54 | 152.0 MiB | 130.49 |
| Story, greedy | 1,120 | 1,376 | 132.00 | 160.96 | 160.63 | 59.1 MiB | 159.47 |
| Story, temperature 0.75 | 1,120 | 1,376 | 120.17 | 134.96 | 134.48 | 59.1 MiB | 134.45 |

- **Pre-sized** used ordinary generation with 2,048 rows reserved at startup.
- **Auto fast** used `--fast -c 1024`. The worker found enough GPU memory to hold the additional cache on these runs.
- **Fast with RAM** added `--kv-offload`. This kept the target's initial GPU cache allocation and required the extra capacity to use pinned system RAM. It used a GPU slot for transfers. The helper kept its own small FP16 cache.
- All modes used adaptive batching, CUDA graphs, a 320 MiB reserve, the original Q4_K_M weights and FP16 KV. All decoder weights fit on the GPU. The nonzero temperature used seed 42.

Each configuration also ran one warm-up per prompt, excluded from the medians. All 60 answers matched the corresponding reference output byte for byte, including the seeded story. The [per-request CSV](overflow-measurements.csv) records trial 0 for the warm-up. Its `wall_ms` includes startup for the first request in each process. `decode_tps` excludes loading, cache allocation, prefill and the first token. The application waits for all of those stages, so whole-request throughput can be lower.

## Larger requests under memory pressure

We repeated the C++ workload with 257 output tokens, automatic placement, `--fast` and a larger 512 MiB desktop reserve. Earlier runs moved so much KV data over PCIe that they fell below 100 tokens/s. For heavy spills, the engine now stores a copy of the optional predictor in RAM and uses that GPU memory for more of the target cache. It can still verify history proposals. The full Qwen model and FP16 KV precision stay unchanged.

| Total KV rows | Before fallback | With fallback | Three decode rates with fallback | KV in RAM before → after |
|---|---:|---:|---|---:|
| 2,048 | 116.76 | 115.37 | 115.32, 115.39, 115.37 | 152 → 144 MiB |
| 2,560 | 75.53 | 104.72 | 104.72, 104.61, 104.80 | 230 → 0 MiB |
| 3,072 | 57.32 | 101.36 | 102.04, 101.36, 101.09 | 300 → 48 MiB |

The fallback activated for the last two rows. It first saves a 221 MiB copy of the draft matrices in system RAM. The KV figures cover the target cache alone. Allocation changed between runs on this desktop. The target started with 23.8 MiB of weights in system RAM before the change and 32.8 MiB afterward. Each rate is for decode only. The first request at a new size can incur a one-time transfer or allocation cost. The 3,072-row result has very little margin above 100. Longer prefixes or less available VRAM can bring it below that target.

## Competing weight and cache transfers

A later 512 MiB check dropped to 82.03 tokens/s at 3,072 rows when 40.2 MiB of weights were also in RAM. The next version cached frequently transferred weights in the borrowed helper memory. With a 608 MiB reserve it had 83.2 MiB of host weights and reached 99.18, 133.39 and 78.79 tokens/s respectively. The final placement decision counts both weights and KV traffic when deciding whether to move the predictor.

| Final fast worker | Initial weights in RAM | 2,048 rows | 2,560 rows | 3,072 rows |
|---|---:|---:|---:|---:|
| 512 MiB reserve | 0 MiB | 158.88 | 136.20 | 131.33 |
| 608 MiB reserve | 43.0 MiB | 135.67 | 133.60 | **98.04** |

The [pressure trials](overflow-pressure.csv) include the single follow-up check, the weight cache experiment and both final sets. These are separate runs on a shared desktop, so changes in VRAM usage confound comparisons between versions. The final 608 MiB run put 132 MiB of the 3,072-row cache in RAM and missed 100 tokens/s. In a separate run with the usual 320 MiB fast reserve, automatic placement measured 185.95, 155.53 and 103.62 tokens/s for the three sizes. Use the reserve that your other applications need. Larger reserves leave less room for the model.

## How to use it

```sh
./build/bin/qvl --stdio --fast
./build/bin/qvl --fast -c 1024 --ctx-limit 4096 -f tests/prompts/fibonacci.txt -n 1025
```

Leave automatic placement enabled for everyday use. Pass `--kv-offload` if you want to avoid allocating extra GPU memory for the target KV cache. Watch stderr for `KV growth` and the amount of cache in RAM. `--ctx-limit` controls the maximum input plus output allowance. `-n` and the worker's `max_tokens` still cap how much text is generated. The [protocol](stdio.md#context-growth-and-output-limits) explains the difference and how to request longer answers.

## Reproduce

```sh
python3 tests/overflow.py
python3 tests/overflow.py --fast
python3 tools/benchmark_overflow.py --repeats 3 > /tmp/qvl-overflow.csv
python3 tools/benchmark_overflow.py --pressure-reserve 512 > /tmp/qvl-pressure.csv
python3 tools/benchmark_overflow.py --pressure-reserve 608 > /tmp/qvl-tight.csv
```

The [benchmark script](../tools/benchmark_overflow.py) checks matched output across modes in its default run. The pressure option runs the three larger prompts in one fast worker and checks output consistency across repetitions. The [integration test](../tests/overflow.py) additionally checks a growing text continuation, constrained image OCR, reuse of an expanded cache, explicit limits, cancellation and recovery. The [architecture notes](architecture.md#memory-and-correctness) explain how the engine overlaps cache transfers with inference.
