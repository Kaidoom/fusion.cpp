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
