#include "llama-ext.h"
#include "llama-model.h"

#include <cstdio>

static uint8_t get_last(const ggml_tensor * t) {
    uint8_t x;
    ggml_backend_tensor_get(t, &x, ggml_nbytes(t) - 1, 1);
    return x;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <Nano MTP GGUF with Q8_0 embedding and output>\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    ggml_backend_load_all();

    // Use the same small file for both loads. Change bytes only in the private RAM copy.
    auto mp = llama_model_default_params();
    mp.load_mode       = LLAMA_LOAD_MODE_NONE;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers    = 0;
    mp.load_mtp        = true;
    auto * target = llama_model_load_from_file(argv[1], mp);
    GGML_ASSERT(target && target->output && target->tok_embd);
    const auto check = [&](bool share_output, bool share_input, const char * label) {
        auto * draft = llama_model_load_mtp_from_file(argv[1], mp, target);
        GGML_ASSERT(draft && draft->output && draft->tok_embd);
        GGML_ASSERT(draft->output != target->output && draft->tok_embd != target->tok_embd);
        GGML_ASSERT(llama_model_shared_output_bytes(target, draft, ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) == 0);
        GGML_ASSERT((draft->output->data == target->output->data) == share_output);
        GGML_ASSERT((draft->tok_embd->data == target->tok_embd->data) == share_input);
        if (mp.load_mode == LLAMA_LOAD_MODE_NONE && !mp.check_tensors) {
            GGML_ASSERT((get_last(draft->output) == get_last(target->output)) == share_output);
            GGML_ASSERT((get_last(draft->tok_embd) == get_last(target->tok_embd)) == share_input);
        }
        llama_model_free(draft);
        fprintf(stderr, "PASS %s\n", label);
    };

    check(true, true, "identical weights, separate tensor headers");
    if (llama_supports_mmap()) {
        mp.load_mode = LLAMA_LOAD_MODE_MMAP;
        check(false, false, "mmap fallback");
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    mp.check_tensors = true;
    check(false, false, "tensor validation fallback");
    mp.check_tensors = false;

    const auto flip = [](ggml_tensor * t) {
        const uint8_t x = get_last(t) ^ 1;
        ggml_backend_tensor_set(t, &x, ggml_nbytes(t) - 1, 1);
    };
    flip(target->output);
    check(false, true, "last-byte output mismatch");
    flip(target->tok_embd);
    check(false, false, "both mismatch");
    flip(target->output);
    check(true, false, "last-byte input mismatch");
    flip(target->tok_embd);
    check(true, true, "repeated load after freeing drafts");
    llama_model_free(target);
    llama_backend_free();
}
