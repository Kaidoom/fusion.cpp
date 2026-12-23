#include "speculative.h"
#include "llama-ext.h"
#include "models/models.h"

#include <memory>
#include <stdexcept>
#include <string>

static void test_dflash2_reserve() {
    using graph = llama_model_dflash::graph_dflash2;
    llm_graph_params params = {};
    params.ubatch.n_tokens = 256;
    params.ubatch.n_seqs_unq = 1;
    params.n_outputs = 3;
    GGML_ASSERT(!graph::can_trim_reserve(params, 8));
    auto reserve = params;
    reserve.is_reserve = true;
    GGML_ASSERT(!reserve.allow_reuse(params));
    GGML_ASSERT(graph::can_trim_reserve(reserve, 8));

    // Keep every row of a short or full block for each sequence.
    reserve.ubatch.n_seqs_unq = 2;
    reserve.n_outputs = 6;
    for (uint32_t n : { 6u, 12u, 16u }) {
        reserve.ubatch.n_tokens = n;
        GGML_ASSERT(!graph::can_trim_reserve(reserve, 8));
    }
    reserve.ubatch.n_tokens = 256;
    GGML_ASSERT(graph::can_trim_reserve(reserve, 8));
    reserve.n_outputs = 0;
    GGML_ASSERT(!graph::can_trim_reserve(reserve, 8));
    reserve.n_outputs = 256;
    GGML_ASSERT(!graph::can_trim_reserve(reserve, 8));
}

static void test_nano_block_readout() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_NEMOCHONK, llama_model_default_params()));
    GGML_ASSERT(model);
    auto & hp = model->hparams;
    hp.n_embd = 3072;
    hp.n_layer_all = 40;
    GGML_ASSERT(llama_model_dflash2_default_layer_input(model.get()) == LLAMA_LAYER_INPUT_ATTN_MIX);

    // A bundled MTP layer is outside the target trunk.
    hp.n_layer_all = 41;
    hp.n_layer_nextn = 1;
    GGML_ASSERT(llama_model_dflash2_default_layer_input(model.get()) == LLAMA_LAYER_INPUT_ATTN_MIX);
    hp.n_layer_nextn = 0;
    GGML_ASSERT(llama_model_dflash2_default_layer_input(model.get()) == LLAMA_LAYER_INPUT_DEFAULT);
    hp.n_layer_all = 40;
    hp.n_embd = 4096;
    GGML_ASSERT(llama_model_dflash2_default_layer_input(model.get()) == LLAMA_LAYER_INPUT_DEFAULT);
}

int main() {
    test_nano_block_readout();
    test_dflash2_reserve();
    GGML_ASSERT(common_dflash_parse_layer_input(nullptr, nullptr) == LLAMA_LAYER_INPUT_NONE);
    GGML_ASSERT(common_dflash_parse_layer_input("attn_mix", nullptr) == LLAMA_LAYER_INPUT_ATTN_MIX);
    GGML_ASSERT(common_dflash_parse_layer_input("mean", nullptr) == LLAMA_LAYER_INPUT_DEFAULT);
    GGML_ASSERT(common_dflash_parse_layer_input(nullptr, "attn_input") == LLAMA_LAYER_INPUT_ATTN_MIX);
    GGML_ASSERT(common_dflash_parse_layer_input(nullptr, "layer_input") == LLAMA_LAYER_INPUT_DEFAULT);
    GGML_ASSERT(common_dflash_parse_layer_input("attn_mix", "attn_input") == LLAMA_LAYER_INPUT_ATTN_MIX);
    GGML_ASSERT(common_dflash_parse_layer_input("mean", "layer_input") == LLAMA_LAYER_INPUT_DEFAULT);

    auto rejects = [](const char * source, const char * tap, const char * message) {
        try {
            common_dflash_parse_layer_input(source, tap);
        } catch (const std::runtime_error & e) {
            return std::string(e.what()).find(message) != std::string::npos;
        }
        return false;
    };
    GGML_ASSERT(rejects("attn_mix", "layer_input", "conflicting DFlash metadata"));
    GGML_ASSERT(rejects("mean", "attn_input", "conflicting DFlash metadata"));
    GGML_ASSERT(rejects("", nullptr, "dflash.target.feature_source"));
    GGML_ASSERT(rejects(nullptr, "", "dflash.target_feature_tap"));
    GGML_ASSERT(rejects("attn_input", "attn_input", "dflash.target.feature_source"));
    GGML_ASSERT(rejects("mean", "mean", "dflash.target_feature_tap"));
    return 0;
}
