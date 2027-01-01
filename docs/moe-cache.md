# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | optional RAM cache for memory-mapped experts, in MiB (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

Fusion leaves the host tier disabled unless you request it. With an explicit host budget, `--moe-cache-fit` selects `mmap` unless you specify a load mode. The fit keeps your thread counts and preserves the draft microbatch when increasing the target's prefill microbatch.

Contexts using an MoE cache keep Fusion's two graph arenas. The cache can borrow space in the main scheduler's compute buffers, so its graphs must track that scheduler's allocations. DFlash2 drafts also keep separate plans for feature injection and drafting. Other contexts can use the upstream graph arenas for different microbatch shapes.

With CUDA or Vulkan, batches of up to eight tokens can look up and fill the cache on the device when host expert weights are pinned, including memory-mapped weights pinned at load. A CPU share, borrowed workspace, host cache, rotated weights or tracing keeps routing on the host.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

For host lookups, Fusion visits the cached gate and up weight views together before either matrix multiplication. This lets CUDA fuse both projections with SwiGLU when the kernel supports it. When uploads overlap computation, both the cache hits and the newly uploaded experts use the same operation order. Enabling fusion can change rounding and sampled output.

### Balancing FlashNext cache misses

For the single-CUDA FlashNext layout (512 experts, top 10, width 2560), `LLAMA_MOE_REUSE=1` with a CPU share strictly between 0 and 1 enables dynamic scheduling. Use `LLAMA_MOE_BALANCE=0` to restore fixed scheduling and the reserved zero slots. Cache tracing selects the fixed path for replay.

After the cache fills, the planner counts how many rows use each missing expert in a batch of 2 to 8 tokens. An upload serves every row using that expert. CPU execution pays for each row. The planner estimates both costs for each split and minimizes the longer side, with repeated experts first in the upload order. Coefficients come from pinned IQ weights on Zen 5 and PCIe 4 x16. The policy uses actual routes and expert sizes, without measuring device speeds at runtime.

In modes 1 and 2, each group of layers with the same expert layout can deviate from its cumulative fixed-share quota by at most one token's worth of assignments. Later windows account for the difference. Other batch sizes keep the fixed quota. CUDA skips CPU routes via an ID of -1 in the device map. The host cache never treats a skip ID as a resident slot. The usual MMQ guard slot remains allocated.

With `LLAMA_MOE_STATS=1`, closing a cache reports plan counts and how many assignments shifted in each direction relative to the fixed quota. Changes in device assignment can change floating-point rounding and sampled output.

### Balancing Qwen4-35B-A3B cache misses

The Qwen4 path is opt-in. It targets the 40-layer Qwen4Exp layout with 256 experts, eight selected per token, width 2048 and expert width 512. Fusion checks the actual weights in each cache pool. Gate and up must have the same type. If any pool has an unsupported layout, the whole cache keeps the fixed CPU share.

| Gate and up | Down |
| --- | --- |
| Q2_K | IQ4_XS |
| Q3_K or IQ4_XS | IQ4_XS or Q4_K |
| Q4_K | IQ4_XS, Q4_K, Q5_K or Q6_K |
| Q5_K or Q6_K | Q6_K |
| Q8_0 | Q8_0 |
| IQ3_S | IQ3_S or IQ3_XXS |
| IQ2_XXS | IQ3_S or IQ2_S |
| IQ3_XXS, IQ2_S, IQ2_XS or IQ1_M | IQ3_S |

This covers all seven pools in GSQ-RCO Q4_K_S and all eight in GSQ-RCO IQ3_S. Each pool tracks its own CPU quota. The proportional cache allocation stays in place. FlashNext layer budgets do not apply.

UD-Q4_K_XL uses Q4_K gate/up with Q5_K or Q6_K down and Q5_K gate/up with Q6_K down. UD-Q6_K_XL uses Q6_K throughout its routed experts. On Zen 5, `GGML_CPU_SPARSE_FFN=2` uses the CUDA matrix-vector grouping and reduction order for these four layouts. The ordinary CPU path remains available on other processors.

The Q8_0 layout requires all three routed expert matrices to use Q8_0. The N-gram table, attention and shared experts can use other formats. On Zen 5, `GGML_CPU_SPARSE_FFN=2` uses the same eight-value dot product groups as CUDA for these experts. Other CPUs can still use balancing and the regular CPU kernels. Small differences in activation rounding can change sampled tokens.

For a single CUDA device, set `LLAMA_MOE_REUSE=1` and `LLAMA_MOE_BALANCE=1` with a CPU miss share strictly between zero and one. Try `--moe-cache-cpu-share 0.75` and compare against `--moe-cache-cpu-share 0` at the same cache size. The share applies to misses once the cache fills. A high hit rate leaves less work to move to the CPU.

On a single Ada GPU with CUDA 12 or later, four-token batches (for example, three DFlash2 proposals and one target token) can process hits while a second stream uploads missing experts from pinned memory. Other batch sizes keep the ordinary upload path. With balancing enabled, overlap defaults to on for a single IQ4_XS pool and off for the other Qwen4 layouts. Set `GGML_CUDA_MOE_OVERLAP=1` to try overlap or `0` to disable it. With a high cache hit rate, the extra GPU pass can take longer than the uploads it hides. Use `LLAMA_MOE_STATS=1` to check for `overlapping CUDA expert uploads with cached routes` in the log.

If a four-token Qwen4 batch has no new expert slots to upload, the fill pass would add zeros to the hits. CUDA can skip that pass when the sum reuses the hit buffer and the intermediate results have no other consumers. CUDA graphs keep separate replays for the two paths. A later upload still waits for its transfer before reading the new slots.

To reproduce the hybrid test, also set `LLAMA_MOE_SHARED=1` to schedule the shared expert alongside CPU work and `GGML_CUDA_MOE_SPARSE_UPLOAD=1` to copy only active CPU results when possible. Keep the draft depth, cache size and sampling settings fixed when comparing the two paths.

### Qwen4 down-projection LoRA

Set `LLAMA_MOE_LORA=1` alongside the balancing options above to keep a switchable adapter on the split expert path. This is opt-in. It applies to the 40-layer Qwen4-35B-A3B layout on one CUDA device with pinned host expert weights. Supported routed down projections use BF16 rank two or F32 rank one. The loader reports how many it placed on CUDA. Allow 2.5 MiB per adapted layer for these matrices, in addition to the non-expert adapter weights.

Each expert row runs in one pass. Fusion combines the unquantized SwiGLU activations for the selected rows and applies the down adapter once, using the original expert IDs. A gate or up adapter, a gate or up bias, or an unsupported down adapter keeps that layer on the ordinary path. Other adapter tensors use the normal LoRA implementation. CPU and GPU rounding can still change generated text.

The base GGUF stays unchanged. Use the normal `--lora` or `--lora-scaled` options to load an adapter. To free the adapter buffers, start the server without those options. Setting a loaded adapter's scale to zero leaves its storage allocated.

### FlashNext IQ3_S layer budgets

With dynamic scheduling, an 80% CPU miss share and borrowed prefill space, the 48-layer FlashNext IQ3_S layout can use a different split of persistent VRAM. Set `LLAMA_MOE_LAYER_BUDGET=0` to use the proportional split with all other scheduling settings unchanged. The server logs `applied FlashNext IQ3_S layer budgets` when the adjustment takes effect.

The slot changes in `llama_moe_balance_slots` are a fixed profile calibrated on a Ryzen 9 9900X and RTX 4080 with two DFlash2 proposals. We replayed recorded expert selections with different pool capacities. The estimate compares CPU work for the missing rows with the cost of uploading and running the other experts. Pools that saved more time per extra byte received more slots. The normal eviction policy still chooses which experts occupy them.

The allocator first fits the proportional cache, including its credit for borrowed space. It checks the first layer, layer count and size of an expert in each pool. The adjustment must fit the original allocation after alignment and padding. If a change exceeds a third of any pool or the new slots exceed its expert count, the entire cache keeps the proportional split. The original capacities still determine how many layers move into borrowed space, subject to the storage limits. The checks run again when the KV cache grows.

### Uploading CPU expert results

Each CPU expert batch contains one row per selected route, including zero rows for work assigned to the GPU. For FlashNext on NVIDIA Ada (SM 89), the CUDA backend reads the active rows directly from mapped, pinned host memory and writes zeros for the skipped rows on the device. The merged tensor keeps its original row order and F32 precision. This changes only the return of CPU results. The expert weights, cache replacement policy and CPU share stay the same.

FlashNext uses the fast path by default for 2,560 values per row, ten routes per token and one to three tokens. For Qwen4, explicitly set `GGML_CUDA_MOE_SPARSE_UPLOAD=1` to enable it for 2,048 values per row, eight routes per token and one to four tokens. The single-token limit is five active rows on FlashNext and two on Qwen4. Larger batches use the fast path for up to two thirds of the rows. Denser batches, pageable buffers, evaluation callbacks and unsupported layouts use the regular transfer. The route IDs must still be live when the scheduler starts the copy.

Set `GGML_CUDA_MOE_SPARSE_UPLOAD=0` before starting the server to compare with the full transfer. Keep the cache budget, CPU share, prompt and draft depth fixed. Compare time per verification round as well as generation speed, since different samples can change draft acceptance.

### Nano two-token CUDA verification

On NVIDIA Ada (SM 89), both Nano MXFP4 and mixed IQ experts can use a specialized matrix-vector kernel for two tokens with ten routes each. The kernel uses the fixed 768 by 4096 up projection and 4096 by 768 down projection to select the number of output rows per warp. For the MXFP4 down projection it reads aligned words from the existing 17-byte blocks. This needs no weight conversion or extra cache space.

Dispatch is automatic for packed route IDs, contiguous expert banks and F32 outputs. The up projection shares its activation across the ten routes of each token. The down projection has a separate activation for each route. A negative route ID still writes zeros. Other devices, shapes and strides keep their existing paths.

On Ada, single-column MXFP4 and routed verification use two packed words per lane to preserve the reduction order of the Nano kernels. Multi-column dense MXFP4 uses the four-word configuration.

For Nano MXFP4 and mixed IQ models, the CUDA backend can pack the capped squared ReLU directly into the Q8_1 input of the down projection. This saves one CUDA launch and avoids writing and reading a 320 KiB F32 intermediate per eligible pass. The down projection uses the same 90 KiB of temporary Q8_1 storage as before. The model weights, KV cache and MoE slot budget stay unchanged.

This fusion runs automatically on SM 89 for two tokens and ten routes when the down projection is the only consumer. It keeps the F32 result if it is requested as output or used elsewhere. Other batch sizes, incompatible projections and pending dependencies retain the separate operations.

### Nano mixed IQ experts

Nano GSQ-RCO IQ3_S uses two expert projections, with 768 inputs, 4096 intermediate values, 512 experts per layer and ten routes per token. Fusion enables dynamic scheduling only if every IQ expert pool uses one of the following pairs.

| Up | Down |
|---|---|
| IQ3_S or IQ3_XXS | IQ3_S, IQ3_XXS or IQ2_S |
| IQ2_XXS | IQ2_S |

On one CUDA GPU, set `LLAMA_MOE_REUSE=1` and `LLAMA_MOE_BALANCE=2` with a CPU miss share strictly between zero and one. A starting point on Zen 5 with PCIe 4 x16 is `--moe-cache-cpu-share 0.90`. The scheduler uses each pair's actual byte count and maintains a separate quota per pool. Unsupported pairs and mixtures of MXFP4 and IQ expert pools keep fixed scheduling.

Set `GGML_CUDA_MOE_OVERLAP=1` to overlap pinned expert uploads with cached work during two-token verification. As on MXFP4, the second pass waits for the copies before reading new slots. On Ada, the matrix-vector kernels group rows by route. For Zen 5 builds, `GGML_CPU_SPARSE_FFN=2` fuses the up projection, capped squared ReLU and down projection for one or two tokens. Other CPUs retain the generic computation. The CPU kernel uses CUDA-style activation groups and can change sampled output.

For a comparison with the original scheduler and CPU path, set `LLAMA_MOE_BALANCE=0` and `GGML_CPU_SPARSE_FFN=0`. Mode 3 applies only to MXFP4. An MXFP4 MTP draft still works with an IQ target, but its Q8_0 embedding and output cannot share the IQ3_S file's BF16 embedding and Q4_K output.

### Nano layer budgets

#### GSQ-RCO IQ3_S

With the mixed IQ settings above, set `LLAMA_MOE_SHARED=2` and `LLAMA_MOE_BORROW=1`. The weighted policy supports `--moe-cache-cpu-share` from 0.85 to 0.90. Lower CPU shares can increase the number of GPU uploads. The server logs `applied Nano IQ3_S layer budgets` when the planner recognizes all seven pools and their layer assignments.

Early layers such as 4 and 9 often spend more time computing misses on the CPU. The planner gives their pools more slots and moves more late layers from the largest pool into the prefill workspace during generation. It checks the combined size of all seven persistent banks, including alignment and guard slots. No pool gives up more than a third of its slots. Small caches and other layer layouts keep the proportional allocation.

The workspace split uses the same 1.6 weighting and recency rule as MXFP4. For IQ the planner caps the extra movement at one layer per 80 borrowed slots. The CPU miss quota and MTP settings stay unchanged. Set `LLAMA_MOE_LAYER_BUDGET=0` to compare with proportional allocation. Compare both time per draft and decode throughput because the new placement can change sampling and draft acceptance.

#### MXFP4

For Nano MXFP4 with 28 routed layers, `LLAMA_MOE_BALANCE=2`, `LLAMA_MOE_REUSE=1`, `LLAMA_MOE_SHARED=2`, `GGML_CPU_SPARSE_FFN=2`, `GGML_CUDA_MOE_OVERLAP=1` and `LLAMA_MOE_BORROW=1`, the CUDA host planner can give the early layers more persistent cache space. It counts each borrowed slot as 1.6 slots when deciding how many later layers share the prefill workspace. The actual slot count and CPU share stay unchanged.

This policy applies to CPU shares from 0.5 to 0.85 with at least 64 slots per routed layer on average across both pools and 48 per moved layer in the borrowed pool. When the split moves extra layers, both pools rank eviction candidates by age squared divided by two to the power of the frequency class. This gives recent use more weight. The planner still protects all routes in the current batch and prioritizes misses shared by multiple tokens for upload.

With this weighted split and `LLAMA_MOE_BALANCE=2`, the planner also spreads uploads across two-token verification steps. One copy can overlap cached GPU work. When the CPU has handled fewer misses than its running quota, the planner raises the estimated cost of additional copies in the same layer. At ten or more distinct misses it keeps the original cost estimate to avoid overloading the CPU. This changes the timing of transfers while keeping the same CPU quota and cache size.

Set `LLAMA_MOE_LAYER_BUDGET=0` to restore the proportional split and normal eviction rule. Changing the split can change which experts run on each device and therefore the sampled output.

### Reducing small Nano uploads

To trade CPU work for fewer PCIe transfers, change `LLAMA_MOE_BALANCE=2` to `LLAMA_MOE_BALANCE=3` with the Nano MXFP4 settings above. This makes `--moe-cache-cpu-share` a **soft target** when the weighted split moves extra layers. Use mode 2 to keep the normal quota.

During two-token verification, a layer can skip one 3.1875 MiB expert upload if only the quota calls for it and the CPU can handle all misses in at most five rows. An expert used twice counts as two rows. Each layer must upload again before it can skip another transfer. Resetting the layer clears that permission. Without the weighted split the scheduler keeps mode 2 behavior.

The cutoff was measured on a Ryzen 9 9900X and RTX 4080. Compare uploads and time per draft at the same cache size. Fewer transfers can come with fewer cache hits and different MTP acceptance, so also check end-to-end throughput.

### Sharing the GPU budget with Nano MTP

On a single discrete CUDA GPU, the server can keep part of a separate Nano MXFP4 draft's experts in VRAM. This example uses one slot and one MTP proposal per round.

```sh
LLAMA_MTP_SHARE=1 LLAMA_NANO_MTP_CACHE_MIB=820 \
    llama-server -m "$TARGET" --model-draft "$DRAFT" --spec-type draft-mtp \
    --spec-draft-n-max 1 --spec-draft-ngl all --spec-draft-cpu-moe \
    --parallel 1 --gpu-layers all --cpu-moe --load-mode none \
    --moe-cache-fit --fit off --fit-target 1280
```

The CPU holds all 1,632 MiB of draft expert weights. The draft has its own cache of recently and frequently used experts. A miss copies an expert to the GPU for computation. The target's CPU miss share and prefill workspace remain independent.

Automatic fitting deducts the requested draft budget before sizing the target cache. At 820 MiB the draft can cache 256 of its 512 experts. Increase `--fit-target` to leave more memory free. A different target cache size can change expert placement and sampled responses.

Use a whole number from 36 through 1631 MiB. The server needs enough space for both caches. Check the startup log for the fitted target and draft budgets. Fixed cache sizes, cache tracing, tensor checks and unsupported layouts bypass the split. With `--spec-draft-cpu-moe` alone, draft experts remain on the CPU. Remove both that flag and `LLAMA_NANO_MTP_CACHE_MIB` to restore the GPU-resident draft.

For long contexts, set `LLAMA_MOE_AUTO_UBATCH=1` with `--moe-cache-fit` to allow smaller physical batches. A large prefill workspace can otherwise leave too little memory for the expert cache even on a short prompt. Fusion measures the full context and retries with half as many tokens per microbatch, down to 128. It stops when the estimated budget covers the cache and any requested Nano MXFP4 draft allocation. The estimate excludes potential savings from sharing weights until both models load. The server logs the selected `--ubatch-size` and the actual cache budgets separately.

For example, try `--ctx-size 524288 --batch-size 2048 --ubatch-size 2048` with the settings above. A smaller microbatch can slow prefill and limit image tokens. It leaves the context size, logical batch and fit margin intact. A fixed positive `--moe-cache-mib` disables the reduction. Leave the variable unset to keep an explicit microbatch fixed. If no cache fits, the normal fallback still applies.

### Fitting a DFlash2 draft

For a DFlash2 draft attached to a target, Fusion sizes the output projection for one anchor plus the maximum proposals per sequence. A large feature injection still uses the configured draft microbatch. During workspace planning, Fusion selects the needed rows before the final normalization and skips the selector for batches larger than the trained blocks. Actual draft blocks keep the complete selector lattice, including when no logits are requested.

With `--spec-type draft-dflash2`, the MoE fitter measures the target and draft together. The draft can use the target's embeddings and output matrix. The target also retains the selected layer inputs for the draft. Compatible target and draft contexts take turns using the same compute buffers. The fitter counts the larger workspace on each backend with unrestricted buffer size. It keeps a conservative sum for backends that can split allocations into multiple chunks. Layer inputs, KV caches and weights still have their own memory requirements.

Fusion keeps separate workspaces when the MoE cache can borrow prefill space or when elastic KV growth can replace the scheduler. A draft must never overwrite experts retained for the next target step. Pipeline parallelism and mismatched devices or buffer types also prevent sharing. Set `LLAMA_SHARE_COMPUTE_BUFFERS=0` to compare with independent workspaces. Check the startup log for `sharing the compute buffers of the parent context`. A fixed `--moe-cache-mib` leaves the savings free. Automatic fitting can spend them on additional experts.

Check the startup log for the selected `--moe-cache-mib`, the device cache size and the active speculative implementation. The draft can still run if fitting fails, so draft acceptance alone does not confirm that the cache is active.

Use a DFlash GGUF exported for the matching target with `general.architecture=dflash`. Other runtimes may use a different architecture and tensor layout even for the same quantization. Choose a compatible export or convert the original checkpoint with the target model metadata.

Fitting and inference use the same target feature. Fusion accepts both metadata conventions.

| Target feature | `dflash.target.feature_source` | `dflash.target_feature_tap` |
|---|---|---|
| Mixed attention input (Qwen4Exp) | `attn_mix` | `attn_input` |
| Normal layer input | `mean` | `layer_input` |

If both fields are present they must agree. Unknown values are rejected. If neither is present, Qwen4-35B-A3B DFlash2 uses the mixed attention input. Other targets, including FlashNext, use the normal layer input. Check the `DFlash layer input` log entry when investigating low draft acceptance.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from available memory when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size` | `--batch-size` (at most 2048), when the larger compute buffers take at most a quarter of the memory left for the cache; else 1024 by the same test. A prompt uploads the experts that it uses once per ubatch |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. With automatic loading on an integrated GPU, fit can select `mmap` to leave more RAM for the cache. |
| `--moe-cache-cpu-share` | by the part of the host experts that the cache holds. With pinned host experts: 0.75 below a quarter, 0.5 below a half. With mmap'd host experts that fit in the available RAM: 0.9 below a half. 0 from a half on, on an integrated GPU, or with other backends |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. Integrated GPUs also account for host RAM. Unlocked mapped experts can be reclaimed. CUDA reserves up to 4 GiB for their page cache. |

The CPU share is not measured on the machine: the best value is higher when the RAM is fast against the link to the device, and lower when it is slow. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | off | Set to `1` to fill persistent slots in layer order before the first graph. This can increase startup time and change initial routing. |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
