# fusion.cpp

**Run mixture-of-experts (MoE) models larger than your GPU memory.** Fusion is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that keeps the GGUF format, native chat templates and OpenAI-compatible `llama-server` API.

Fusion keeps frequently used experts in VRAM and the remaining weights in system RAM. On a cache miss, the CPU can run the missing expert while the GPU processes other experts. If several tokens need the same expert, uploading it once over PCIe can be faster. Fusion uses the actual routes in each batch to decide which work to move.

[Build](#build-with-cuda) | [Run a model](#run-a-model) | [FlashNext example](#flashnext-on-a-16-gb-gpu) | [Measurements](#measurements) | [MoE cache guide](docs/moe-cache.md)

## What Fusion changes

Use [`master`](https://github.com/Kaidoom/fusion.cpp/tree/master) for the stable build. The [`experimental`](https://github.com/Kaidoom/fusion.cpp/tree/experimental) branch adds separate CUDA graphs for the two DFlash2 passes and removes intermediate copies in the draft convolutions and token selector.

- **Cache sizing.** `--moe-cache-fit` estimates how much VRAM is available for experts after accounting for the model, context, compute buffers and requested headroom. With DFlash2, it measures the target and drafter together, including shared tensors and the buffer that carries target features.
- **Expert scheduling.** For supported FlashNext layouts, the scheduler accounts for the size of each missing expert and how many tokens need it. CUDA can skip routes assigned to the CPU. On Ada GPUs, short verification batches can transfer just the active CPU results.
- **Memory reuse.** FlashNext can use idle prompt-processing buffers and space reserved for future KV cache growth to hold more experts during short conversations. As the context grows, Fusion gives space back to the KV cache. The configured context limit stays the same.
- **Speculative decoding.** Qwen4-35B-A3B DFlash2 drafts can use the mixed attention input they were trained on. Fusion honors the draft's feature-source metadata and handles older checkpoints that omit it.

The most specialized paths target one NVIDIA GPU, one active sequence and the FlashNext layout with 512 experts and 10 active experts per token. Other models and hardware can use the usual llama.cpp paths. See the [cache guide](docs/moe-cache.md) for the exact conditions and controls.

## Build with CUDA

You need CMake, Ninja and a C++ compiler supported by your CUDA toolkit. This example targets an RTX 4080. For another GPU, change `89` to its CUDA architecture or omit the architecture option for automatic selection.

```sh
git clone https://github.com/Kaidoom/fusion.cpp.git
cd fusion.cpp
cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build --target llama-server --parallel
```

To build the experimental branch, run `git switch experimental` after cloning and before running CMake. Check that `build/bin/llama-server --help` lists `--moe-cache-fit`. The [build guide](docs/build.md) covers other platforms and backends.

## Run a model

Start with a local MoE GGUF. Replace the example path with your model. For a standard split GGUF, point to the first shard and keep the others alongside it.

```sh
build/bin/llama-server --model /models/model.gguf \
    --host 127.0.0.1 --port 8080 --parallel 1 \
    --ctx-size 8192 --flash-attn on \
    --moe-cache-fit --fit-target 1536
```

Open [the chat UI](http://127.0.0.1:8080) or query [the models endpoint](http://127.0.0.1:8080/v1/models). The [server guide](tools/server/README.md) covers the OpenAI-compatible API, multimodal input and request options.

Check the startup log for the selected cache size and CPU share. A model that already fits in VRAM may need no expert cache. `--fit-target` is a startup estimate in MiB. Increase it if another application needs VRAM. Set `--moe-cache-mib` to request a specific cache size.

## FlashNext on a 16 GB GPU

This example enables the opt-in scheduling and memory features for Qwen3.8-Flash-Next. Allow enough system RAM for the host weights. The test server used about 76 GiB of resident memory. Replace the three GGUF paths with the main weights, the matching extra shard and the DFlash2 draft for the same model. The `--ple` option supplies the additional GGUF shard explicitly. Omit that option and its path when the loader discovers every required shard automatically.

```sh
env LLAMA_MOE_REUSE=1 LLAMA_MOE_BORROW=1 LLAMA_MOE_ELASTIC=1 \
    LLAMA_MOE_STAGED=1 LLAMA_MOE_SHARED=1 GGML_CPU_SPARSE_FFN=1 \
    LLAMA_MOE_STATS=1 OMP_PLACES=cores OMP_PROC_BIND=close \
    build/bin/llama-server \
    --model /models/flashnext.gguf --ple /models/flashnext-extra.gguf \
    --model-draft /models/flashnext-dflash2.gguf \
    --host 127.0.0.1 --port 8080 --parallel 1 \
    --gpu-layers all --cpu-moe --override-tensor '^token_embd\.weight=CPU' \
    --load-mode none --lazy-mode off --fit off --fit-target 1500 \
    --moe-cache-fit --moe-cache-cpu-share 0.8 \
    --ctx-size 131076 --batch-size 4096 --ubatch-size 4096 \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 \
    --spec-type draft-dflash2 --spec-draft-ngl all --spec-draft-n-max 2 \
    --spec-draft-n-ubatch 256 --spec-draft-sampling probabilistic \
    --spec-draft-type-k q4_0 --spec-draft-type-v q4_0 \
    --jinja --reasoning on --reasoning-effort medium --reasoning-budget 32768 \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0
```

`--fit off` disables the general layer fitter. The separate MoE fitter still sizes the expert cache. The CPU share of 0.8 applies to **cache misses** after the cache fills. The scheduler can adjust individual batches around that target. Try `LLAMA_MOE_BALANCE=0` for a fixed-share comparison.

On one Ada GPU with CUDA 12 or later, try `--moe-cache-cpu-share 0.75` for FlashNext IQ3_S. With the settings above, both 0.75 and 0.8 let Fusion compute cached experts while a separate CUDA stream uploads missing weights. This path handles three-token batches, including verification of two drafts. Look for `overlapping CUDA expert uploads with cached routes` in the server log. Set `GGML_CUDA_MOE_OVERLAP=0` to compare with serial uploads at the same CPU share.

On a Zen 5 build with AVX-512 VBMI, BITALG and VNNI, set `GGML_CPU_SPARSE_FFN=2` for closer agreement with CUDA when an expert moves between devices. This uses 32-element activation scales and follows the CUDA matrix-vector reduction order for eligible FlashNext (2,560 by 640) and Qwen4 (2,048 by 512) sparse experts. It leaves the model files, routing and sampling rules unchanged. Small floating-point differences can still alter a response. Set the variable to `1` for the original sparse CPU path. Mode 2 falls back to mode 1 outside the supported cases.

On the same Zen 5 builds, mode 2 also fuses Mistral Nano's MXFP4 expert projections, tanh soft cap and squared ReLU for batches of one or two tokens. It schedules only the active CPU routes and preserves the CPU dot product's accumulation order and Q8_0 activation scales. Larger batches and other expert shapes use the regular CPU operators. The kernel uses the existing compute workspace and requires no model conversion.

For Mistral Nano MXFP4, set `LLAMA_MOE_REUSE=1 LLAMA_MOE_BALANCE=1` to balance misses between the CPU and a single CUDA device. With pinned host experts on one Ada GPU and CUDA 12 or later, add `GGML_CUDA_MOE_OVERLAP=1` to upload missing weights while cached experts run. Nano uses this path for two-token batches, including MTP verification with one draft token. These options work independently of the Zen 5 kernel. Set `LLAMA_MOE_STATS=1` to check scheduling and upload activity in the server log. Changing expert placement can change sampled responses.

For Nano, also try `LLAMA_MOE_SHARED=1`. For one or two tokens with CPU expert routes, Fusion queues the shared expert on the GPU while the CPU computes misses. Set it to `0` or leave it unset for the original order. On CUDA, a contiguous F32 tanh soft cap followed by squared ReLU can run in one kernel if the intermediate values have no other users. These changes do not require a Zen 5 CPU.

On Nano, `LLAMA_MOE_SHARED=2` starts the router before attention on cached layers with CPU misses enabled. The routed experts use the layer input, so GPU attention can overlap CPU work and transfers. The shared expert still reads the attention result. This scheduling applies to one or two tokens. Larger batches keep the original order.

With early routing, try `LLAMA_MOE_BALANCE=2` and `--moe-cache-cpu-share 0.825` for Nano MXFP4. This mode estimates the cost of two-token verification using timings from a Ryzen 9 9900X and RTX 4080. It accounts for repeated rows and memory bandwidth shared with uploads. It requires the single-GPU overlap settings above and `GGML_CPU_SPARSE_FFN=2`. Other batch sizes use the existing scheduler. Use `LLAMA_MOE_BALANCE=1` to keep the original cost estimates while testing early routing. Changing the estimates or CPU share can change which experts run on each processor.

During two-token Nano verification, the Zen 5 kernel assigns repeated experts to the same worker per weight tile. Each token keeps its own activations and output. Early routing with the settings above uses pinned host memory for the route maps when available. On Ada, Fusion can read up to 13 active CPU rows directly from a mapped buffer, with a regular copy for denser results or unsupported layouts. Set `GGML_CUDA_MOE_SPARSE_UPLOAD=0` to force regular copies. When no new experts need uploading, CUDA can omit the second expert pass if the final add reuses the cached result and no other node needs the intermediate values.

On Ada, two-token Nano verification can compute the Q8_0 query, key and value projections of a recurrent layer in one CUDA kernel. It writes the combined result directly and preserves the existing dot product and reduction order. This requires a shared Q8_1 input from the preceding normalization. Other shapes, other devices and graphs that need an intermediate result keep the separate operations.

For TensorFold Nano DFlash2 drafts without explicit feature metadata, Fusion reads the normalized attention inputs to blocks 1, 11, 20 and 30 for the intermediate taps after blocks 0, 10, 19 and 29. The last tap uses the normalized head input after block 39. This follows [TensorFold's CUDA readout](https://github.com/ashhart/TensorFold/blob/ba89fa4d76068d974b1b09f30f21cc74eb8dd189/zig/src/families/nemochonk/cuda/forward.zig#L130-L163) for the 40-block, 3,072-wide target. Fusion verifies one draft path per request.

For Nano MTP, Fusion writes the indexer keys and attention K/V directly during masked catch-up. The single-slot server reserves separate graph shapes for these updates and for full one-token predictions. Automatic fitting uses the larger workspace on each backend. At 131,072 context with a 256-token draft microbatch and Q4_0 draft KV, this reduced the draft workspace from 277 to 12 MiB on an RTX 4080. The additional capacity goes to the expert cache with `--moe-cache-fit`. A fixed `--moe-cache-mib` leaves the savings available for other GPU work.

For single-slot Nano on one GPU with flash attention and a CPU share of expert misses, set `LLAMA_MOE_ELASTIC=1 LLAMA_MOE_STAGED=1` to lend unused target KV and prefill memory to the expert cache. Fusion fits the full context and starts with 16,384 target cells. Nano grows through 65,536, 131,072, 196,608 and 262,144 cells, stopping at the requested limit or growing to the full window if it needs more. The MTP draft keeps its own full window. Growth briefly pauses inference to copy the attention and indexer caches and rebuild the expert cache. CUDA copies the existing rows directly on the GPU. The extra stages keep more experts resident at intermediate lengths, but can add pauses during large prefills. Changing expert placement can change sampled responses. Leave both variables unset for full allocation at startup.

If a large context leaves no room for the expert cache at startup, use `LLAMA_MOE_AUTO_UBATCH=1` with `--moe-cache-fit`. Fusion can reduce the physical microbatch while keeping the requested context, logical batch and VRAM margin. See [fitting the Nano MTP cache](docs/moe-cache.md#sharing-the-gpu-budget-with-nano-mtp) for the tradeoffs.

CUDA selects the same positions on tied scores during prefill and decode for the 2,048-position lightning indexer. This can change responses relative to builds that chose different tied positions. CPU and GPU expert routing can still affect reproducibility.

On Ada and newer NVIDIA GPUs, vector attention skips masked keys during Nano decode and two-token verification. Each warp visits the positions visible to either query in the original order and applies each query's mask separately. This path requires 256-wide heads, matching Q8_0 or Q4_0 K/V, and a fused top-k mask covering at most a quarter of the key range. For Nano's 2,048 selections it starts at 8,192 key rows. Shorter contexts and other layouts keep the existing kernels.

For Nano prefill, Fusion passes the indexer's selection limit to Flash Attention so that supported backends can skip masked positions ([llama.cpp #35176](https://github.com/ggml-org/llama.cpp/pull/35176)). On an RTX 4080 with 2,048 picks, the wide CUDA kernel starts at 32,768 KV rows. The hint stays off for one or two queries per stream, cache-only passes and indexed KV rows. Set `LLAMA_NANO_SPARSE_PREFILL=0` before launching the server to restore the previous prefill path. The different accumulation order can change sampled responses.

The 256-wide sparse CUDA 8x8 kernel falls back to dense attention on SM 86 due to [a reported correctness issue](https://github.com/ggml-org/llama.cpp/issues/35232).

Nano's four-head indexer also shares key loads and dequantization between two verification queries. Groups of eight CUDA lanes score keys while preserving the vector kernel's floating-point reduction order. Fusion selects this path automatically for one or two queries on Ada and newer NVIDIA GPUs with 128-wide indexer heads and at least 4,096 Q8_0 or Q4_0 key rows. Each query retains its own weights and mask.

For one or two decode rows on Ada and newer NVIDIA GPUs, Fusion builds each long attention mask in parallel tiles of 8,192 positions. Each tile restores the original mask values for the selected positions in its range. This path handles contiguous, aligned FP16 masks with 2,048 direct picks and 8,192 to 1,048,576 positions. Broadcast masks, block selections, auxiliary scores, extra cells and other layouts keep the general kernel.

With a separate Nano MTP file and `--load-mode none`, set `LLAMA_MTP_SHARE=1` to reuse the target's Q8_0 token embedding and output head. Fusion compares every byte at load time and checks the tensor layout and buffer type. A mismatch loads that weight separately. A matching 3072 x 262144 pair saves 816 MiB per tensor on its assigned device. Leave the variable unset to disable sharing.

For Nano on a single discrete CUDA GPU, the server can use verified output-head savings with `--moe-cache-fit --fit off`. With sharing enabled it loads both models before allocating the cache and checks device memory again. It reserves the estimated context and compute buffers, `--fit-target` and 288 MiB for runtime overhead. Only the shared GPU output counts toward cache growth. The startup log prints the initial estimate and the final cache size. The margin is a startup target and can change as other applications use the GPU. Set `--moe-cache-mib` to keep a fixed cache size. Other load modes and `--check-tensors` retain the standard fit.

For Qwen4-35B-A3B RCO Q4_K_S, mode 2 covers Q2_K, Q3_K, Q4_K and IQ4_XS gate/up weights with IQ4_XS down weights, plus the last three gate/up types with Q4_K down weights. On a 16 GiB RTX 4080, try a GPU-resident input embedding, a CPU miss share of 0.90, a 1,728 MiB fit target and up to three draft tokens. Set `LLAMA_MOE_ELASTIC=1 LLAMA_MOE_STAGED=1 LLAMA_MOE_BORROW=1` to let the cache use idle memory at short contexts. Compare against `--moe-cache-cpu-share 0` to measure the cost of running every expert on the GPU.

For Qwen4-35B-A3B with Q8_0 routed experts, the same balancing and upload options work with `GGML_CPU_SPARSE_FFN=2` on Zen 5. Try `--override-tensor '^token_embd\.weight=CPU'` with automatic MoE cache fitting to make more GPU memory available for experts. This moves the input embedding only. See the [supported layouts](docs/moe-cache.md#balancing-qwen4-35b-a3b-cache-misses).

## Measurements

We tested on an RTX 4080 16 GB, Ryzen 9 9900X and 128 GB of DDR5, using Linux, CUDA 13.5, GCC 16 and a Release build targeting SM 89. Both models used GSQ-RCO IQ3_S weights, Q8 K/V and probabilistic DFlash2 with Q4 K/V. The table shows mean **decode** speed for a single request at a time.

| Model | DFlash2 draft | Max draft tokens | Reasoning | Stable | Experimental |
|---|---|---:|---|---:|---:|
| Qwen4-35B-A3B | Q4_K_M | 3 | High | 170.0 tokens/s | 174.8 tokens/s |
| Qwen3.8-Flash-Next | Q4_0 | 2 | Medium | 86.7 tokens/s | 87.8 tokens/s |

Stable averages six 1,024-token responses per model. Experimental averages three. All used the same short C++ coding prompt, temperature 1.0, top-p 0.95, top-k 20 and a 32,768-token reasoning budget. The server was configured for 131,076 tokens. The prompt did not fill that window. Model loading and prompt processing are excluded.

These are observations from one machine. The Stable FlashNext runs used a fixed expert-cache request of 3,550 MiB. Other runs used automatic fitting. In a separate comparison with the cache size held constant, the Experimental changes reduced Qwen4 draft time from 1.855 to 1.545 ms per round. FlashNext spent less time drafting too, but its overall speed varied enough that we could not establish a consistent gain.

<details>
<summary>Benchmark prompt</summary>

> Write a complete C++20 implementation of a bounded thread pool with worker threads, a synchronized job queue, graceful shutdown, futures for submitted work, and detailed comments explaining the design. Be thorough and continue until the token limit if necessary.

</details>

## Credits and documentation

Fusion builds on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ggml](https://github.com/ggml-org/ggml). It incorporates [Aman Gupta's MoE cache fitting work](https://github.com/ggml-org/llama.cpp/pull/34318), adapts [Gaurav Garg's workspace reuse approach](https://github.com/ggml-org/llama.cpp/pull/33473) and draws on [Qwen4 DFlash2 feature capture](https://github.com/ggml-org/llama.cpp/pull/33695). [tandem.cpp](https://github.com/ewhacc/tandem.cpp) and [Basalt-RTX40](https://github.com/FahadAlAlawi/Basalt-RTX40) inspired the focus on hybrid inference.

When reporting performance, include the commit, hardware, model quantization, context length, prompt length and launch options. Remove tokens and private paths from logs before sharing.

[MIT license](LICENSE) | [Model support](docs/models.md) | [CLI](tools/cli/README.md) | [Speculative decoding](docs/speculative.md) | [Performance troubleshooting](docs/development/token_generation_performance_tips.md)

<details>
<summary>Third-party libraries</summary>

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server and client, used by `llama-server`, `llama-cli` and model downloading - MIT License
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT License
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain or MIT-0
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++, used by `llama-server`, `llama service` and the multimodal subsystem - Public domain
- [Cyan4973/xxHash](https://github.com/Cyan4973/xxHash) - Fast non-cryptographic hash algorithm, used by `llama-gguf-hash` - BSD 2-Clause License
- [clibs/sha1](https://github.com/clibs/sha1) - SHA-1 implementation in C, used by `llama-gguf-hash` - Public domain
- [jb55/sha256.c](https://github.com/jb55/sha256.c) - SHA-256 implementation in C, used by `llama-server`, multimodal subsystem and `llama-gguf-hash` - Public domain
- [jb55/rotate-bits.h](https://github.com/jb55/rotate-bits.h) - Single-header bit rotation helpers, used by `sha256.c` - MIT License
- [google/shaderc](https://github.com/google/shaderc) - Shader compilation library, used by Vulkan backend - Apache 2.0 License

</details>
