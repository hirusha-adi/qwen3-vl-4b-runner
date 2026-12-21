# Python worker benchmarks

Measured on 21 December 2026 with the shared 8 GB RTX 5060, Ryzen 7 5700X and the same Qwen3-VL-4B-Instruct Q4_K_M, FP16 KV cache and F16 vision projector as the [CLI benchmarks](performance.md). Each cell is the median of three requests. Rates measure decoding. Wait times cover the complete response from Python's point of view.

## Reusing the model

At the worker's default 2,048-token context, **keeping the process open cut wait times by 2.77× to 5.30×** compared with launching the corresponding CLI command for each request. The model produced the same output bytes on each matched workload.

| Workload | Mode | CLI tok/s | Worker tok/s | CLI wait | Warm worker wait | Speedup |
|---|---|---:|---:|---:|---:|---:|
| Weather explanation, 257 tokens | Ordinary | 139.82 | 141.63 | 8.78 s | 1.87 s | 4.71× |
| Weather explanation, 257 tokens | `--fast` | 186.43 | 114.88 | 10.28 s | 2.29 s | 4.48× |
| Python program, 257 tokens | Ordinary | 139.52 | 141.78 | 8.36 s | 1.87 s | 4.48× |
| Python program, 257 tokens | `--fast` | 246.54 | 142.94 | 9.83 s | 1.86 s | 5.30× |
| Newspaper OCR, 116 tokens | Ordinary | 136.86 | 136.99 | 10.79 s | 3.89 s | 2.77× |
| Newspaper OCR, 116 tokens | `--fast` | 192.33 | 180.32 | 12.18 s | 3.67 s | 3.32× |

- The first weather request took 8.38 s in the ordinary worker and 11.46 s with `--fast`, including 6.38 s and 8.63 s respectively for startup. Warm median prompt processing through the first token took 58.1 ms and 68.5 ms. The program returns a complete JSON line, so callers wait for the full response.
- The worker kept the projector on the CPU. Its first OCR request took 7.69 s in ordinary mode and 6.28 s with `--fast`. Encoding alone took 2.85 s and 2.82 s on subsequent requests. Each request re-encodes its image.
- The ordinary worker fit all decoder weights on the GPU. The fast worker started with 190.1 MiB of decoder weights in system RAM and later reduced that to 157.3 MiB and then 124.5 MiB as memory became available. The three fast prose runs ranged from 95.73 to 127.56 tok/s. The same fast CLI prose runs kept all decoder weights on the GPU. This placement difference limits how well those decode rates isolate the cost of the protocol.
- Cancellation during active text generation took 3.59 ms in ordinary mode and 9.59 ms with `--fast`. Both workers successfully continued after cancellation. This measures text decode cancellation. Image preprocessing and GPU encoding can take longer to return control.

## Constrained output and sampling

The JSON tasks extracted the same headline, newspaper category and nullable issue number as a 24-token object. The text control and constrained runs used the same 131 input tokens. Image extraction used 440. The story used a 29-token prompt and a fixed prefix of 129 generated tokens. Positive temperatures used seed 42.

| Worker workload | Ordinary tok/s | Fast tok/s | Ordinary wait | Fast wait |
|---|---:|---:|---:|---:|
| Text to JSON, prompt only | 135.94 | 129.57 | 257 ms | 287 ms |
| Text to JSON, constrained | 141.29 | 158.88 | 250 ms | 243 ms |
| Text to JSON, constrained at 0.75 | 104.08 | 109.67 | 312 ms | 313 ms |
| Image to JSON, constrained | 136.74 | 98.02 | 3279 ms | 3375 ms |
| Story at 0 | 140.77 | 129.82 | 959 ms | 1038 ms |
| Story at 0.65 | 103.65 | 93.35 | 1285 ms | 1426 ms |
| Story at 0.75 | 103.03 | 83.29 | 1291 ms | 1594 ms |
| Story at 0.80 | 103.67 | 88.16 | 1284 ms | 1506 ms |

The prompt-only control already produced the required JSON. Constrained greedy generation could accept those choices and finish at the closing brace. This example measures a cooperative prompt. When a schema rules out the model's preferred answer, the sampler must search the target vocabulary. Positive temperature also requires reading the logits and sampling across the vocabulary on the CPU. Neither path changes the model weights or KV precision.

## Fitting the fast worker on the GPU

A separate run repeated the fast worker tests with `--context 1024` in the benchmark, equivalent to `Worker("--fast", "-c", "1024")`. The KV allocation fell from 288 to 144 MiB. All decoder weights fit on the GPU for this run. The desktop's available VRAM also changed between runs, so context size alone cannot explain the difference. Every task fit the smaller context and produced the same bytes and token counts. The earlier 2,048-token results remain above for comparison.

| Fast worker, 1,024 context | Decode tok/s | Warm wait |
|---|---:|---:|
| Weather explanation | 175.63 | 1.52 s |
| Python program | 238.69 | 1.14 s |
| Newspaper OCR | 250.18 | 3.45 s |
| Text to JSON, prompt only | 212.81 | 198 ms |
| Text to JSON, constrained | 211.49 | 198 ms |
| Text to JSON, constrained at 0.75 | 139.46 | 260 ms |
| Image to JSON, constrained | 131.17 | 3.24 s |
| Story at 0 | 183.33 | 749 ms |
| Story at 0.65 | 123.42 | 1.09 s |
| Story at 0.75 | 118.62 | 1.13 s |
| Story at 0.80 | 117.42 | 1.14 s |

Cancellation took 4.46 ms. The CPU projector still accounted for 2.82 s of the 3.24 s image-to-JSON wait. Across all three worker configurations, the median difference between Python's warm request time and the worker's `total_ms` was 0.18 ms, excluding cancellation.

Use the smaller context only when the full prompt, visual tokens and requested output fit. Check `mapped` in the startup log and `Updated placement` during use. If the helper pushes weights into system RAM, compare ordinary mode too. These trials changed neither model quantization nor cache precision.

### Reproduce the worker measurements

The [benchmark](../tools/benchmark_worker.py) uses the [Python client](../tools/qvl_worker.py), the original model, FP16 KV, a default 2,048-token context, adaptive prefill batches and the same 320 MiB reserve for both modes. Install the [helper and projector](../README.md#download) and build qvl first. Run one benchmark at a time on the GPU.

```sh
python3 tools/benchmark_worker.py --repeats 3 > /tmp/qvl-worker.csv
python3 tools/benchmark_worker.py --only worker --mode fast --context 1024 > /tmp/qvl-short.csv
python3 tools/benchmark_worker.py --report /tmp/qvl-worker.csv
python3 tools/benchmark_worker.py --report /tmp/qvl-short.csv
python3 tools/benchmark_worker.py --report docs/worker-measurements.csv
```

[Per-request data](worker-measurements.csv) includes the first pass through each task as worker trial 0. The reported medians exclude this pass. The CLI starts a new process every time, alternating ordinary and fast modes. The worker runs a block of all tasks in one ordinary process and repeats the block in one fast process. VRAM availability and clocks can change between blocks. `mapped_mib` records the initial weight placement. The CSV also stores a digest of each generated answer so the report can check consistency across modes and repetitions.

- `wall_ms` measures the time Python waits for a complete answer, including process startup and exit for the CLI. The first worker request includes launch and loading. Later requests include the pipe round trip. The worker sends one complete line, so the application receives the whole answer at once.
- `prefill_ms` ends after the first token is selected. It excludes model loading and image processing. The CLI's `load_ms` already includes `image_ms`. The worker loads the projector lazily and reports that work in the first `image_ms`.
- `decode_tps` counts output tokens after the first and divides by decode time. Plain completion includes the time to predict the stop token, which adds no output token. Constrained decoding stops when the object closes. CLI decode duration is reconstructed from its rounded rate. `wall_tps` divides every output token by the full client wait.
- For `cancel` rows, `wall_ms` measures from sending the cancellation until receipt of the final reply. The client waits 300 ms after submitting a long counting request before cancelling. The test requires at least one generated token and a `cancelled` result.
