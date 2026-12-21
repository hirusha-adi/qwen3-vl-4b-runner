# How qvl runs Qwen3-VL-4B-Instruct

`qvl` runs one sequence with greedy decoding on a CUDA GPU. The [engine](../src/engine.cpp) implements the language model in C++ and CUDA. The pinned llama.cpp libraries provide GGUF parsing, quantization primitives and image encoding.

## Input and image positions

[The tokenizer](../src/tokenizer.cpp) reads the vocabulary and byte-pair merges from the GGUF. It uses PCRE2 for Qwen2 pre-tokenization. [The CLI](../src/main.cpp) wraps one user message in the Instruct template or accepts a raw text completion.

An image prompt takes one still image followed by text. The decoder processes the user and vision start markers, image embeddings, vision end marker, user text and assistant prefix in order. Raw completion, prompt cycling and token ID export are text-only.

[The image encoder](../src/vision.cpp) opens the language model for metadata and uses libmtmd with the matching projector. Each visual token yields four 2,560-element FP32 vectors. The first enters the decoder as an embedding. DeepStack adds one of the remaining vectors to the residual stream after each of the first three blocks. The encoder releases the projector before the engine allocates decoder weights.

Each visual token occupies a separate key/value (KV) cache row. Interleaved multimodal rotary position embeddings (M-RoPE) use time, row and column coordinates. For a 4 × 6 grid, the image occupies 24 cache rows but advances the text position by 6, the longer side. Subsequent text uses a rotary offset of −18 while causal masking still sees all 24 rows.

## Decoder and CUDA kernels

All 36 blocks use a 2,560-wide residual stream, pre-normalization, grouped-query attention and a 9,728-wide SwiGLU feed-forward network. The loader checks tensor shapes and accepts Q4_K, Q5_K and Q6_K matrices with FP32 normalization weights.

- [Projection kernels](../src/projection.cu) use quantized matrix-vector products for up to eight tokens. Decode and draft verification fuse RMS normalization with Q8_1 packing. For two through eight rows, the Q4_K kernel reuses a weight packet across all rows. The Blackwell path interleaves pairs of activation groups for aligned 256-bit loads. Larger batches use FP16 weight tiles and cuBLAS matrix multiplication with FP32 accumulation.
- [Attention kernels](../src/attention.cu) group four query heads per KV head, with 32 query heads and eight KV heads of width 128. Short chunks use parallel online softmax reductions. Chunks of 16 or more tokens use tiled Tensor Core operations. For chunks that need no prediction, the final block only writes the KV cache.
- The default model shares its input weights with the 151,936-row vocabulary projection. GPU argmax selects the next token. Optional drafting indexes pairs of tokens in the current prompt and generated text, then searches for the longest recent suffix match. A match of two or three tokens proposes one continuation token. Four or five propose up to three. Longer matches propose up to seven. The model verifies them together in one pass. A mismatch rewinds the cache cursor to the accepted prefix. The next step overwrites rejected rows.

## Memory and correctness

The engine allocates the full context up front, up to 262,144 rows including image tokens. INT4 and INT8 caches store one FP16 scale per 32 values. FP16 stores values directly. Input embeddings stay in host memory for per-token lookup. Under VRAM pressure, the engine can place entire cache layers in mapped RAM, stream feed-forward weights through two alternating buffers and split the output projection with [CPU workers](../src/cpu_head.cpp).

The engine recaptures CUDA graphs when output pages move or the rotary offset changes. Different cache precisions, batch sizes and CPU placement can change close predictions. [Kernel tests](../tests) check numerical agreement and cache behavior. [Text integration](../tests/integration.py) optionally compares logits with llama.cpp. [Vision integration](../tests/vision.py) checks a known headline with and without graph replay.
