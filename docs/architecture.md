# How qvl runs Qwen3-VL-4B-Instruct

`qvl` runs one sequence with greedy decoding on a CUDA GPU. The [engine](../src/engine.cpp) implements the language model in C++ and CUDA. The pinned llama.cpp libraries provide GGUF parsing, quantization primitives and image encoding.

## Input and image positions

[The tokenizer](../src/tokenizer.cpp) reads the vocabulary and byte-pair merges from the GGUF. It uses PCRE2 for Qwen2 pre-tokenization. [The CLI](../src/main.cpp) wraps one user message in the Instruct template or accepts a raw text completion.

An image prompt takes one still image followed by text. The decoder processes the user and vision start markers, image embeddings, vision end marker, user text and assistant prefix in order. Raw completion, prompt cycling and token ID export are text-only.

[The image encoder](../src/vision.cpp) opens the language model for metadata and uses libmtmd with the matching projector. Each visual token yields four 2,560-element FP32 vectors. The first enters the decoder as an embedding. DeepStack adds one of the remaining vectors to the residual stream after each of the first three blocks. The encoder releases the projector before the engine allocates decoder weights.

Each visual token occupies a separate key/value (KV) cache row. Interleaved multimodal rotary position embeddings (M-RoPE) use time, row and column coordinates. For a 4 × 6 grid, the image occupies 24 cache rows but advances the text position by 6, the longer side. Subsequent text uses a rotary offset of −18 while causal masking still sees all 24 rows.

## Decoder and CUDA kernels

All 36 blocks use a 2,560-wide residual stream, pre-normalization, grouped-query attention and a 9,728-wide SwiGLU feed-forward network. The loader checks tensor shapes, attention dimensions and rotary sections. It reads the supplied K-quant matrices and FP32 normalization weights as stored. It rejects files marked as lossy qvl repacks.

- [Projection kernels](../src/projection.cu) use quantized matrix-vector products for up to eight tokens. Decode and draft verification fuse RMS normalization with Q8_1 packing. Every verification width uses the single-token dot products, lane layout and accumulation order. A warp can reuse weights across the rows it verifies. Q8_1 is transient activation storage used by the ordinary decoder as well. Larger batches use FP16 weight tiles and cuBLAS matrix multiplication with FP32 accumulation.
- [Attention kernels](../src/attention.cu) group four query heads per KV head, with 32 query heads and eight KV heads of width 128. Short chunks use parallel online softmax reductions. Verification partitions the cache by each row’s causal endpoint, using the same reduction order as a serial step. Changing the proposed window length cannot change earlier rows. Chunks of 16 or more tokens use tiled Tensor Core operations. For chunks that need no prediction, the final block only writes the KV cache.
- The default model shares its input weights with the 151,936-row vocabulary projection. GPU argmax selects the next token. Optional drafting indexes pairs of tokens in the current prompt and generated text, then searches for the longest recent suffix match. A match of two or three tokens proposes one continuation token. Four or five propose up to three. Longer matches propose up to seven. The model verifies them together in one pass. A mismatch rewinds the cache cursor to the accepted prefix. The next step overwrites rejected rows.

## Memory and correctness

The engine allocates the full FP16 key and value cache up front, up to 262,144 rows including image tokens. Each token uses 144 KiB across the 36 layers. Input embeddings stay in host memory for per-token lookup. Under VRAM pressure the engine can place entire cache layers in mapped RAM and stream feed-forward weights through two alternating buffers. It stages host-backed output pages in GPU scratch space and computes every vocabulary row with the same GPU kernel. Moving a page no longer switches the quantization and dot products to CPU Q8_K.

For large prefill chunks the engine reassembles resident and streamed rows in the same FP16 tile before calling cuBLAS. This preserves the GEMM dimensions and reduction order across different placements. If KV has to spill and at least one cache layer fits, one GPU slot serves as a staging buffer. For each host-backed layer the engine copies the used prefix into this slot once per chunk and writes only the new rows back. Short decode and verification calls access the cache directly. When the cache alone exceeds the GPU allocation budget, the engine allows an extra 320 MiB margin if space permits, because it cannot free output pages that are already in RAM.

The engine recaptures CUDA graphs when output pages move or the rotary offset changes. Verification targets the same greedy sequence as the ordinary runner with the same model, device, prompt and prefill settings. Different implementations or prefill batch sizes can round differently. In particular qvl’s FP16 cache does not undo the original GGUF quantization.

[Projection tests](../tests/test_projection.cu) check output bits against repeated single-token calls for widths one through eight, including residuals and SwiGLU. [Attention tests](../tests/test_attention.cu) check the same property across partition boundaries and shifted rotary positions. [Text integration](../tests/integration.py) checks rollback, a coding regression and optionally llama.cpp logits. [Vision integration](../tests/vision.py) reads a known headline. [Complete-response tests](../tests/workloads.py) require every drafted response to match the undrafted bytes and validate the requested output.
