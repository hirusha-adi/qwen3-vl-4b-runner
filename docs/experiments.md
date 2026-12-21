# CUDA tuning notes

The [benchmark report](performance.md) covers end-user workloads. The [CSV](measurements.csv) contains individual trials. These tests ran on the same shared RTX 5060. Rates are median decode tokens per second unless labeled prefill. Small differences can disappear with changes in GPU load.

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
