# CUDA tuning notes

The [benchmark report](performance.md) covers end-user workloads. The [CSV](measurements.csv) contains individual trials. These tests ran on the same shared RTX 5060. Rates are median decode tokens per second unless labeled prefill. Small differences can disappear with changes in GPU load.

## Automatic context growth

The [overflow benchmarks](overflow.md) use requests that have already consumed the initial 1,024 rows before timed decoding starts. See the [raw samples](overflow-measurements.csv) for startup and warm trials.

| Experiment | Observation on the shared RTX 5060 |
|---|---|
| Stage FP16 KV layers across a second CUDA stream | With 152 MiB of KV in RAM, 1,792 input tokens and 257 generated tokens, fast decode reached a median 130.54 tokens/s. Outputs matched the pre-sized worker. |
| Prepare sampling noise concurrently with GPU work | On the seeded 0.75 story, ordinary decode went from 98.57 to 120.17 tokens/s. Forced offload went from 116.86 to 134.48. All 60 output digests matched the earlier run. |
| Keep the predictor active while reserving 512 MiB for other programs | At 2,560 and 3,072 rows the transfers dominated. Medians fell to 75.53 and 57.32 tokens/s. |
| Use the predictor's GPU allocation for KV above the 192 MiB spill threshold | The same two tests reached 104.72 and 101.36 tokens/s. The fallback is conditional because the helper improves throughput when the cache fits. |

A follow-up stress test reached only 82.03 tokens/s with simultaneous weight and KV transfers. The worker now also caches frequently transferred weights in the predictor allocation and includes both kinds of traffic in the placement threshold. The [pressure trials](overflow.md#competing-weight-and-cache-transfers) show a remaining bandwidth limit at 3,072 rows with a 608 MiB desktop reserve.

## Persistent worker checks

The [worker tests](../tests/stdio.py) exercise one live model through a pipe. These checks cover correctness and isolation. The [worker benchmarks](worker-performance.md) measure the same protocol from Python. The 2,048-token fast worker initially placed 190.1 MiB of decoder weights in system RAM. A separate 1,024-token run fit the decoder on the GPU and improved the median prose speed from 114.88 to 175.63 tokens/s. Output bytes matched across both runs. Desktop memory availability varied.

| Combination | Observed result |
|---|---|
| Greedy text, newspaper, landscape, same newspaper, same text | The headline and visual token count repeated. The two text replies matched the standalone CLI byte for byte in both ordinary and fast runs. |
| Image plus integer enum | The worker classified the landscape correctly and returned a single JSON object. |
| Schema plus conflicting prompt at temperature 0.65 | The prompt requested a code fence, an extra key and out-of-range values. The response parsed and met the declared constraints. A one-token limit returned an empty string with `length`. |
| Seeded sampling with and without `--fast` | The tested structured reply and the story at temperature 0.8 matched across modes. Changing the story seed changed the answer. |
| Invalid JSON, unreadable image, invalid bounds and cancellation | Each failed request returned its own status and the worker remained usable. A separate default-settings check cancelled projector loading, then read the newspaper successfully. |
| Shared desktop GPU with limited free memory | The persistent worker used the CPU projector. The one-shot CLI can release the projector before loading the decoder. GPU-resident projector reuse still needs a live test with enough free VRAM. |

## From history lookup to adaptive prediction

The goal was to improve open-ended writing and original code while preserving every greedy output byte from `7f8d5f9`. Three lines of work ran in parallel, covering attention and packing, projection kernels and proposal quality. Timed GPU jobs ran one at a time. These are local experiments on a desktop GPU. [Final results](performance.md) include stricter checks on ordinary output. The [CSV](measurements.csv) retains the screens and the slower trials.

### Which proposals helped

The [weather explanation](../tests/prompts/prose.txt) and [Python file search](../tests/prompts/code.txt) produced 256 timed tokens after the first prediction. Early trials used context 2,048 and batch 8. The first four rows compare three normal outputs per cell to the saved baseline. The neural predictor screens use three iterations of `--bench` per cell, followed by separate output comparisons. All numbers are median decode tokens/s.

| Candidate | Weather | Python | Decision |
|---|---:|---:|---|
| Original greedy | 139.50 | 141.23 | Keep as the byte reference |
| History lookup, up to seven | 144.43 | 154.32 | Keep for long matches |
| External 32 MiB n-gram table | 146.69 | 167.51 | Skip the extra dataset |
| Same table, stricter continuation cutoff | 152.85 | 180.81 | Helped code but fell short on prose |
| BF16 helper, one guess | 159.25 | 190.75 | A short window helps prose |
| BF16 helper, two guesses | 151.08 | 210.96 | More code predictions survive |
| BF16 helper, three guesses | 127.15 | 195.33 | Too many wasted passes on prose |
| BF16 helper, four guesses | 109.51 | 194.57 | Reject as a fixed policy |
| Q8 helper, one guess | 163.05 | 206.17 | Lower helper memory cost |
| Q8 helper, two guesses | 161.23 | 230.05 | Good code throughput |
| Q8 helper, three guesses | 140.18 | 226.64 | Reserve for confident continuations |

The [EAGLE-3 checkpoint](https://huggingface.co/taobao-mnn/Qwen3-VL-4B-Instruct-Eagle3) predicts only candidate IDs. Only the helper receives the extra 8-bit packing. Its matrix payload falls from about 416 to 221 MiB. The real model remains the original Q4_K_M, with a full FP16 cache. A draft error costs time. Every emitted token still comes from the full target model.

We tested 20 combinations of score gaps and maximum depth on each prompt. The adaptive policy checks a second candidate at the **same** position when the two best scores differ by less than 2. It continues a chain only after gaps of at least 3, then 4. These are empirical cutoffs. On the prose prefix, taking the second choice 23 times in 119 forks helped the target finish in 161 steps. On Python, 10 second choices won in 41 forks. Strong matches in the prompt or answer still bypass the helper. See [how the branches share the prefix](architecture.md#adaptive-verification-with---fast).

The `Threshold screen` rows in the CSV list the fork, second and third score gaps and maximum depth in order. A cutoff of 99 was used to effectively disable a continuation or force a fork. These were single runs for selecting a policy. The short code screen below timed 128 tokens. Its kernel-only variants leave the helper off.

### Which CUDA changes helped

| Experiment | Observation |
|---|---|
| Contiguous softmax statistics only | Three visible 256-token runs reached 142.57 on prose and 142.51 on Python. Further KV loop unrolling did little. |
| Capture input and output copies in CUDA graphs | The short code screen measured 141.63 alone and 139.90 with the statistics change. Retain the existing transfer path. |
| Pack the attention result directly in the final reduction | Removed one activation pass per block. The short code screen reached 144.33 alone and 147.36 with contiguous statistics. |
| Combine both attention changes with adaptive branches | Four 256-token runs improved prose from 179.93 to 190.67 and Python from 234.04 to 240.51. Keep both. Each branch and its packed activations matched serial decoding bit for bit. |
| Paired Q4_K integer operations with the original FP32 order | Passed bitwise checks but the 128-token code screen fell to 133.39. An alternate weight layout reached 138.38. With BF16 drafting and fused attention, both combinations stayed below 156 on prose and 210 on Python. Keep the original layout. |
| Vary warps per block and loop unrolling | Nine schedules passed bitwise checks at two, three and four rows. The two most common widths kept the original four warps and two-way unroll. The four-row mixed schedule gained 1.37% initially and 1.08% on a repeat with 21 iterations. The gain covered only projections at that width, so we kept the simpler launch policy. |
| Fit the cache to the requested output and tile the helper | A 36-token input plus 257 outputs needs 292 KV rows. This uses 41.1 MiB of target cache, down from 288 MiB at context 2,048. Eight-row helper tiles remove three duplicate BF16 matrices, a second cuBLAS handle and batch-sized work buffers. |

Memory pressure can dominate small kernel gains. In the four-run comparison on the longer C++ prompt, 121.7 MiB of weights initially spilled to RAM and placement changed repeatedly. The same binary measured 79.33 to 204.56 tokens/s. In another round with 640 MiB reserved for the desktop, the adaptive medians fell to 83.55 for C++, 114.05 for station JSON and 92.15 for the image. Output parity held. The CSV labels that build `Before memory tuning`. The final fast preset targets 320 MiB free and keeps the placement checks active. An explicit `--reserve 640` restores the larger cushion. Slowdowns can recur as other applications use more memory.

### Helper startup

The 436,899,680-byte checkpoint must pass the pinned SHA-256 check before use. Both loaders accepted the original and rejected a copy with one changed bit. Five alternating host-only loads after warm-up measured 1,537 ms median with the bundled implementation and 495 ms with OpenSSL Crypto. CMake selects OpenSSL when available, with the bundled implementation as a fallback. These times include reading and checking the helper. They do not contribute to decode throughput.

## Changes for output fidelity

The current runner prioritizes preserving the original Unsloth Q4_K_M and the greedy result. The [current measurements](performance.md) include only runs with the FP16 cache. The historical Blackwell experiments cover revisions through `3284ecd`. Some of their flags and code paths have since been retired.

| Earlier approach | Why it changed | Current behavior |
|---|---|---|
| Repack 37 tensors to Q4_K | Changed the tied vocabulary weights and internal matrices | Load the original GGUF and reject marked repacks |
| INT4 or INT8 KV | Rounding could change the next prediction and all following text | Store keys and values as FP16 |
| Paired activation packets in verification | Different Q4_K accumulation order from greedy decode | Share the one-token projection arithmetic across the verification window |
| Divide attention partitions by draft width | Softmax reduction order depended on the number of proposals | Keep the same active partitions per causal row |
| Split output projection across CPU and GPU | Rebalancing could switch the dot-product format for a word | Stage offloaded rows through GPU memory for the same GPU computation |
| Tokenize template separator independently | Leading newlines merged differently from the rendered conversation | Encode the separator with user text, with control-token parsing disabled |

The fused RMS and Q8_1 packing, GPU argmax, CUDA graphs, skipped final-layer work and accepted KV prefix reuse remain. The earlier INT4 drafted Fibonacci loop made its speed misleading. The new integration check compares the first 513 generated tokens with and without drafting. The complete-response checks also catch changes in wording, numbers or whitespace.

### FP16 under VRAM pressure

- The 27,349-token archive prompt used 3,848.1 MiB for combined keys and values. Directly reading host-backed layers in each attention tile took 119.82 seconds to prefill. Copying their prefixes to a shared GPU slot once per chunk reduced that to 73.78 seconds on a second run. Both returned the correct answer. These are individual runs on a shared GPU with 29 and 26 layers resident respectively.
- Splitting a feed-forward down projection into separate cuBLAS calls at a placement-dependent row could change score bits. The 512-token coding prompt with 128-token chunks produced the same text but a logit cosine of 0.99999649 between the resident and offloaded runs. Reassembling each tile before GEMM restored exact equality. The projection test covers split positions inside a tile, at a boundary and in the last partial tile.
- When all output pages were already in RAM, a desktop VRAM increase stopped one long-prompt trial. The engine now leaves up to 320 MiB of additional headroom in that state. With this change the archive prompt passed again in 75.43 seconds at 362.6 prefill tokens/s with 28 of 36 cache layers on the GPU. Sudden memory pressure can still abort a run. It never lowers the precision in response.

## Blackwell experiments

We studied [Basalt at 8d78deb](https://github.com/jesdga95/basalt/tree/8d78deb50f27ea540adea76af8a5c8293ab7aee3) in `other/basalt`. The [license](../third_party/basalt-LICENSE) is included. The runner uses its own Qwen3-VL implementation. These files informed the experiments.

- `src/models/gemma4/kernels/glue.cu` recomputes a row’s RMS in independent blocks that each pack a slice. Applying this to Qwen's 2,560-wide input removed 73 separate launches per single-token step across 36 layers and the output. Tests compare packed bytes with separate RMS and quantization kernels. The first text build measured 134.81 on the short synthetic benchmark. In a controlled comparison the separate path gave 136.62 and fusion gave 141.23. A separate 256-token prose sample was byte-identical.
- `src/kernels/cuda/native_mmvq_single.cuh` suggested packing Q4_K data for warp-level integer products. Changing single-token dot-product order gave 135.88 against 135.55 and changed rounding. Kept the conventional single-token path. Reusing a weight packet across several verification rows was more useful.
- `src/dense/forward_chunk.cpp` and `src/dense/forward_ops.hpp` skip unused final-layer work. Non-final prompt chunks now write the last layer’s K and V without computing Q, attention output or the feed-forward network. On 4,096 input tokens, prefill rose from 2,791 to 2,882. Decode stayed near 120.
- `src/dense/session_decode.cpp` retains accepted draft state. qvl verifies a linear sequence, so it keeps the anchor and accepted KV rows by advancing the cursor. The next call overwrites rejected rows. With the final-layer change, this raised a mixed-acceptance numbered continuation from 203.49 to 257.50, accepting 24 of 35 proposals in each case. An earlier INT4 run changed some words after rejection. The earlier mixed-rejection regression used INT8. It now checks the FP16 continuation against ordinary greedy output.

For the first two comparisons the order was baseline, candidate, candidate, baseline with three warm runs per launch. The chunk and cursor tests used the same order with two long runs and three short runs per launch. The numbered prompt contains three lines of “The quick brown fox jumps over the lazy dog.” prefixed by `1. ` through `3. `, then `4. The quick brown fox`. Flags were `--raw --batch 8 --kv 8 --draft 7 -n 49 --bench 3`. The long test used `--depth 4096 -c 4352 -n 65 --bench 2`.

### Short synthetic test

```sh
./build/bin/qvl -p 'Compute the Fibonacci sequence in C++ and print it.' \
    -c 2048 --depth 512 -n 129 --bench 3
```

This cycles input IDs, so the model sees a repeated conversation. Use it to isolate fixed-length kernel costs. The [natural coding prompt](../tests/prompts/fibonacci.txt) is a separate workload.

| Weights | Graphs | INT4 cache | INT8 cache | FP16 cache |
|---|---|---:|---:|---:|
| Original | on | 140.50 | 139.29 | 140.29 |
| Original | off | 138.51 | — | — |
| Compact | on | 151.10 | 152.35 | 150.28 |

Graphs remain enabled. INT4 leaves room for longer contexts. The compact file changed input embeddings, the vocabulary projection and selected internal matrices. It was retired.

### Other candidates

The two screening passes used three repetitions per candidate and six for the reference that bracketed each pass. A dash indicates an untested combination. The names match the CSV.

| Candidate | Change | Pass 1 | Pass 2 |
|---|---|---:|---:|
| fused | Reference after RMS fusion | 139.56 | 136.93 |
| packet | Single-row packet kernel | 139.95 | — |
| pair | Pair activation groups | — | 138.36 |
| bw | Streaming weight loads and 256-bit activation reads | — | 137.55 |
| qkv | Merge Q, K and V launch grids | — | 133.00 |
| at-unroll | Unroll decode and partial-result merge loops | 139.90 | — |
| at-compact-unroll | Unroll with packed cache conversion | 138.09 | — |
| at-reduce | Parallel four-warp merge | 140.26 | — |
| at-reduce-unroll | Merge plus unrolling | 140.60 | — |
| at-reduce-wider | Change attention partition lengths | 142.00 | 133.75 |
| at-finish | Sixteen-warp output merge | — | 138.26 |

The packet variant with compact weights scored 152.17 against 151.45. None of the single-token candidates showed a convincing repeatable gain. In particular, the faster first pass for `at-reduce-wider` reversed on retest. Experimental binaries were left out of the runner.

## Drafting and verification

The first lookup strategy searched for four-token suffixes and waited eight tokens after a complete miss. It helped copying and some repeated structures. On the matched coding prompt with INT4 it accepted 0/13 and fell from 137.63 to 134.59. With INT8 it accepted 16/16 and rose from 141.23 to 157.38. Changing the cache can change the sequence and proposal opportunities. One FP16 run group moved 479–783 MiB of weights into RAM during desktop activity and fell to 31.17. This measures offload cost.

We tested shorter suffixes with one proposal for two- or three-token matches, up to three for four or five and up to seven thereafter. A miss pauses lookup for two tokens. The table uses the original weights, INT8, three warm runs, fixed lengths and the same verification kernel.

| Prompt and timed tokens | Original four | Three | Two |
|---|---:|---:|---:|
| Coding, 128 | 159.68 | 158.70 | 167.93 |
| Stations, 384 | 173.71 | 165.31 | 193.65 |
| Rename, 242 | 415.59 | 400.06 | 406.89 |

The two-token index improved both new-generation tasks and cost about 2% on the rename. It is used only when drafting is requested.

In parallel, we extended fused normalization to verification, interleaved activation groups for aligned 256-bit loads on Blackwell, and specialized all verification widths from one through eight. The old path read weights twice at widths five through seven. Each change was tested as part of this combination. Four warm rename runs with the original four-token index gave the following results.

| Maximum proposals | Earlier verification | Paired loads and fused verification |
|---:|---:|---:|
| 3 | 360.72 | 366.09 |
| 5 | 312.45 | 371.27 |
| 7 | 413.17 | 431.39 |

The warm-up captures the single-token graph. The first measured draft can still capture additional verification widths. See the [complete-response measurements](performance.md) for both changes together with graph setup, normal stopping and output validation.

## Vision and long inputs

Loading the decoder and projector together in the upstream multimodal CLI exhausted free VRAM. CPU projector offload worked. The integrated runner encodes first, releases the projector and then allocates the decoder. The newspaper headline test passed with default graphs, with 64-token batches and graphs off, and with the CPU encoder build.

The 27,349-token retrieval test returned the expected word. At that length the INT4 cache used 1,082.3 MiB. The runner moved 328.5 MiB of weights to host memory and measured 1,371 prefill tokens/s in the first run. The last INT4 build also passed with 1,349 prefill tokens/s under varying offload. Two output tokens are too few for a useful decode measurement. The configured 262,144-token ceiling is a capacity limit. Retrieval at that length has not been measured.
