#include "speculative.h"
#include "../src/llama-ext.h"

#include <stdexcept>
#include <string>

int main() {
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
