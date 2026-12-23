#include "common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// An unmasked catch-up needs every hidden state. Masking all rows only needs the cache writes.
static std::vector<float> run(llama_model * model, bool masked) {
    auto params = llama_context_default_params();
    params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    params.n_ctx = 4096;
    if (masked) {
        params.n_outputs_max = 1;
        params.n_outputs_max_per_seq = 1;
    }
    params.n_batch = params.n_ubatch = 256;
    llama_context_ptr ctx(llama_init_from_model(model, params));
    GGML_ASSERT(ctx);
    llama_set_embeddings_nextn(ctx.get(), true, masked);

    const int32_t width = llama_model_n_embd_nextn(model);
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> state((size_t) params.n_batch*width);
    std::vector<float> result;
    common_batch batch(ctx.get());
    llama_pos pos = 0;
    auto decode = [&](int n, bool output) {
        batch.clear();
        for (int i = 0; i < n; ++i, ++pos) {
            float * h = state.data() + i*width;
            for (int j = 0; j < width; ++j) {
                h[j] = 0.01f*((pos*367 + j*17 + j*pos)%211 - 105);
            }
            const int idx = batch.add((pos*271 + 100 + int(output))%vocab, pos, 0, output);
            GGML_ASSERT(batch.set_embd_state(idx, { h, 1, (size_t) width }));
        }
        GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        if (output) {
            const float * logits = llama_get_logits_ith(ctx.get(), 0);
            const float * hidden = llama_get_embeddings_nextn_ith(ctx.get(), 0);
            GGML_ASSERT(logits && hidden);
            result.insert(result.end(), logits, logits + vocab);
            result.insert(result.end(), hidden, hidden + width);
        }
    };

    // Cross the sparse indexer threshold and rewind the proposal after each batch.
    for (int n : { 1, 2, 7, 256, 256, 256, 256, 256, 256, 256, 256, 2, 1 }) {
        decode(n, false);
        decode(1, true);
        --pos;
        GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos, -1));
    }
    return result;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <Nano MTP GGUF>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    ggml_backend_load_all();
    auto params = llama_model_default_params();
    params.load_mtp = true;

    llama_model * model = llama_model_load_from_file(argv[1], params);
    GGML_ASSERT(model);
    const auto reference = run(model, false);
    const auto masked = run(model, true);
    GGML_ASSERT(!reference.empty() && std::all_of(reference.begin(), reference.end(), [](float x) { return std::isfinite(x); }));
    GGML_ASSERT(masked == reference);
    fprintf(stderr, "PASS %zu logits and hidden state values match after catch-up\n", masked.size());
    llama_model_free(model);
    llama_backend_free();
}
