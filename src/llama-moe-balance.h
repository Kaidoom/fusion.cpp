#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// One controller per group of layers with the same expert layout.
struct llama_moe_balance {
    static constexpr int max_tokens = 8;
    int owed = 0; // misses owed to the CPU relative to the configured share

    // The cache sends the most frequently selected misses to the device first.
    // An upload serves all of an expert's rows, but the CPU computes each row.
    int choose(const std::vector<int32_t> & misses, const std::vector<uint32_t> & frequency,
               std::size_t bytes, int tokens, int used, int quota) {
        const int count = (int) misses.size();
        if (count == 0 || tokens < 2 || tokens > max_tokens) {
            return quota;
        }

        int hist[max_tokens + 1] = {};
        for (int32_t e : misses) {
            const uint32_t n = frequency[e];
            if (n == 0 || n > (uint32_t) tokens) {
                return quota;
            }
            ++hist[n];
        }

        // Approximate overlap times in us from pinned IQ experts on Zen 5 and PCIe 4 x16.
        const float mib = (float) bytes / (1024*1024);
        const float cpu_row = 19.0f*mib;
        const float upload  = 44.0f*mib;
        const float device  = 2.7f*tokens*used;
        int best = 0;
        int host = 0;
        int rows = 0;
        float cost = device + upload*count;
        for (int n = 1; n <= tokens; ++n) {
            for (int j = 0; j < hist[n]; ++j) {
                ++host;
                rows += n;
                const float elapsed = std::max(cpu_row*rows, device + upload*(count - host));
                if (elapsed < cost) {
                    best = host;
                    cost = elapsed;
                }
            }
        }

        // Move at most one token's worth of work across windows. Repay it on later calls.
        const int target = owed + quota;
        best = std::clamp(std::clamp(best, target - used, target + used), 0, count);
        owed = target - best;
        return best;
    }
};
