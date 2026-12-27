#include "fit.h"

#include <limits>

int main() {
    constexpr size_t MiB = 1024*1024;
    constexpr size_t reserve = 700*MiB;
    constexpr size_t floor = reserve + common_mtp_cache_guard;
    constexpr size_t base = 1024*MiB;
    constexpr size_t shared = 816*MiB;
    constexpr size_t experts = 2048*MiB;
    constexpr size_t full = floor + base + shared;

    constexpr size_t head = 1632*MiB;
    constexpr size_t target_min = 81*3264*1024 + MiB;
    GGML_ASSERT(common_nano_mtp_cache("36", head, full) == 36*MiB);
    GGML_ASSERT(common_nano_mtp_cache("1631", head, full) == 1631*MiB);
    GGML_ASSERT(common_nano_mtp_cache("820", head, 820*MiB + target_min) == 820*MiB);
    GGML_ASSERT(common_nano_mtp_cache("820", head, 820*MiB + target_min - 1) == 0);
    GGML_ASSERT(common_nano_mtp_cache("820", head, full) == 820*MiB);
    GGML_ASSERT(common_nano_mtp_cache("820", head, 820*MiB) == 0);
    GGML_ASSERT(common_nano_mtp_cache("820", 0, full) == 0);
    GGML_ASSERT(common_nano_mtp_cache("820", head - MiB, full) == 0);
    GGML_ASSERT(common_moe_next_ubatch(2048, -1, "820", head) == 1024);
    GGML_ASSERT(common_moe_next_ubatch(1024, 820*MiB + target_min - 1, "820", head) == 512);
    GGML_ASSERT(common_moe_next_ubatch(1024, 820*MiB + target_min, "820", head) == 0);
    GGML_ASSERT(common_moe_next_ubatch(1024, 300*MiB, "820", 0) == 0);
    GGML_ASSERT(common_moe_next_ubatch(1024, 300*MiB, nullptr, head) == 0);
    GGML_ASSERT(common_moe_next_ubatch(200, 0, nullptr, 0) == 128);
    GGML_ASSERT(common_moe_next_ubatch(128, 0, "820", head) == 0);
    GGML_ASSERT(common_moe_next_ubatch(64, -1, nullptr, 0) == 0);
    GGML_ASSERT(common_nano_mtp_cache(nullptr, head, full) == 0);
    for (const char * invalid : { "", "0", "-1", "35", "1632", "820mb", "18446744073709551616" }) {
        GGML_ASSERT(common_nano_mtp_cache(invalid, head, full) == 0);
    }

    GGML_ASSERT(common_mtp_cache_size(base, 0, full, reserve, experts) == base);
    GGML_ASSERT(common_mtp_cache_size(base, 0, floor + base - MiB, reserve, experts) == base - MiB);
    GGML_ASSERT(common_mtp_cache_size(0, shared, full, reserve, experts) == 0);
    GGML_ASSERT(common_mtp_cache_size(base, shared, 0, reserve, experts) == base);
    GGML_ASSERT(common_mtp_cache_size(base, shared, full, reserve, experts) == base + shared);
    GGML_ASSERT(common_mtp_cache_size(base, shared, full + MiB, reserve, experts) == base + shared);
    GGML_ASSERT(common_mtp_cache_size(base, shared, full, reserve, base + MiB) == base + MiB);
    GGML_ASSERT(common_mtp_cache_size(base, shared, full, reserve + 512*MiB, experts) == base + shared - 512*MiB);
    GGML_ASSERT(common_mtp_cache_size(base, shared, floor + base - MiB, reserve, experts) == base - MiB);
    GGML_ASSERT(common_mtp_cache_size(base, shared, floor, reserve, experts) == 0);
    GGML_ASSERT(common_mtp_cache_size(base, shared, 1, reserve, experts) == 0);
    GGML_ASSERT(common_mtp_cache_size(base, std::numeric_limits<size_t>::max(), full, reserve, experts) == base + shared);
}
