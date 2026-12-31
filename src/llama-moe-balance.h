#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <vector>

// The two CUDA passes must both support skipped routes for gate, up and down.
inline bool llama_moe_qwen4_layout(const std::vector<ggml_tensor *> & experts) {
    if (experts.size() != 3) {
        return false;
    }
    const auto * gate = experts[0];
    const auto * up   = experts[1];
    const auto * down = experts[2];
    if (gate->type != up->type || !ggml_are_same_shape(gate, up) ||
            gate->ne[0] != 2048 || gate->ne[1] != 512  || gate->ne[2] != 256 || gate->ne[3] != 1 ||
            down->ne[0] != 512  || down->ne[1] != 2048 || down->ne[2] != 256 || down->ne[3] != 1) {
        return false;
    }

    switch (gate->type) {
        case GGML_TYPE_Q8_0:
            return down->type == GGML_TYPE_Q8_0;
        case GGML_TYPE_Q2_K:
            return down->type == GGML_TYPE_IQ4_XS;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ4_XS:
            return down->type == GGML_TYPE_IQ4_XS || down->type == GGML_TYPE_Q4_K;
        case GGML_TYPE_Q4_K:
            return down->type == GGML_TYPE_IQ4_XS || down->type == GGML_TYPE_Q4_K ||
                   down->type == GGML_TYPE_Q5_K || down->type == GGML_TYPE_Q6_K;
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return down->type == GGML_TYPE_Q6_K;
        case GGML_TYPE_IQ3_S:
            return down->type == GGML_TYPE_IQ3_S || down->type == GGML_TYPE_IQ3_XXS;
        case GGML_TYPE_IQ2_XXS:
            return down->type == GGML_TYPE_IQ3_S || down->type == GGML_TYPE_IQ2_S;
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ1_M:
            return down->type == GGML_TYPE_IQ3_S;
        default:
            return false;
    }
}

// Nano routes through a latent up and down pair without a separate gate.
inline bool llama_moe_nano_layout(const std::vector<ggml_tensor *> & experts, bool iq = false) {
    if (experts.size() != 2) {
        return false;
    }
    const auto * up   = experts[0];
    const auto * down = experts[1];
    if (up->ne[0] != 768 || up->ne[1] != 4096 || up->ne[2] != 512 || up->ne[3] != 1 ||
            down->ne[0] != 4096 || down->ne[1] != 768 || down->ne[2] != 512 || down->ne[3] != 1) {
        return false;
    }
    if (!iq) {
        return up->type == GGML_TYPE_MXFP4 && down->type == GGML_TYPE_MXFP4;
    }
    if (up->type == GGML_TYPE_IQ2_XXS) {
        return down->type == GGML_TYPE_IQ2_S;
    }
    return (up->type == GGML_TYPE_IQ3_S || up->type == GGML_TYPE_IQ3_XXS) &&
           (down->type == GGML_TYPE_IQ3_S || down->type == GGML_TYPE_IQ3_XXS || down->type == GGML_TYPE_IQ2_S);
}

inline bool llama_moe_nano_iq_share(float cpu_share) {
    return cpu_share >= 0.85f && cpu_share <= 0.90f;
}

// In Nano GSQ-RCO, several early layers have small pools and run out of cached experts first.
// Match the projections as well as the layers. Two pairs have identical byte counts.
template<class Group, class Size>
bool llama_moe_nano_iq_slots(std::vector<Group> & groups, Size alloc_size) {
    static constexpr struct {
        ggml_type up;
        ggml_type down;
        int32_t delta;
        std::initializer_list<int32_t> layers;
    } profile[] = {
        { GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_XXS, -140, { 3, 7, 12, 13, 14, 15, 17, 19, 22, 24, 25, 29, 34, 36, 37 } },
        { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_S,    120, { 4 } },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S,     40, { 5, 32 } },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS,  100, { 8, 10, 23 } },
        { GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,     60, { 9 } },
        { GGML_TYPE_IQ3_S,   GGML_TYPE_IQ2_S,   -100, { 18, 30, 33 } },
        { GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,    -40, { 20, 27, 28 } },
    };
    if (groups.size() != std::size(profile)) {
        return false;
    }

    // Limit each donor to a third of its slots and check all padded bank sizes before committing.
    std::size_t before = 0;
    std::size_t after  = 0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto & g = groups[i];
        const auto & p = profile[i];
        const int32_t slots = g.n_slots;
        if (g.ref.size() != 2 || g.ref[0]->type != p.up || g.ref[1]->type != p.down ||
                !std::equal(g.layers.begin(), g.layers.end(), p.layers.begin(), p.layers.end()) ||
                slots < 80 || slots < -3*p.delta || slots + p.delta > (int32_t) p.layers.size()*512) {
            return false;
        }
        before += alloc_size(g, g.n_slots);
        after  += alloc_size(g, g.n_slots + p.delta);
    }
    if (after > before) {
        return false;
    }
    for (std::size_t i = 0; i < groups.size(); ++i) {
        groups[i].n_slots += profile[i].delta;
    }
    return true;
}

// Later Nano layers share more experts across the two verification tokens. Weight each
// borrowed slot by 8/5 when splitting layers, leaving more persistent slots per early layer.
inline int32_t llama_moe_nano_borrow(int32_t layers, int32_t slots, int32_t available, float cpu_share, bool mixed_iq = false) {
    // Only the largest of the seven IQ pools borrows space. Keep more slots per IQ layer.
    const bool supported = mixed_iq ? layers == 15 && llama_moe_nano_iq_share(cpu_share) :
                                      layers == 28 && cpu_share >= 0.5f && cpu_share <= 0.85f;
    if (!supported || slots + int64_t(available) < 64*layers) {
        return 0;
    }
    const int32_t moved = (int32_t) std::lround(layers*8.0*available / (5.0*slots + 8.0*available));
    if (mixed_iq) {
        return std::min(moved, available/80);
    }
    return available >= 48*moved ? moved : 0;
}

inline double llama_moe_eviction_score(int64_t age, int frequency_class, bool prefer_recent) {
    // Squaring the age ranks by age/sqrt(2^class) without a square root.
    const double elapsed = (double) age;
    return std::ldexp(prefer_recent ? elapsed*elapsed : elapsed, -frequency_class);
}

// plan() has already installed the new slots. Hide them from the first pass and skip CPU routes in both.
template<class Fill>
inline void llama_moe_split_slots(int32_t * dst, const int32_t * slots, std::size_t n,
        const std::vector<Fill> & cpu, const std::vector<Fill> & fills) {
    for (std::size_t i = 0; i < n; ++i) {
        dst[2*i]     = slots[i];
        dst[2*i + 1] = -1;
    }
    for (const auto & f : cpu) {
        dst[2*f.expert] = -1;
    }
    for (const auto & f : fills) {
        dst[2*f.expert]     = -1;
        dst[2*f.expert + 1] = f.slot;
    }
}

// One controller per group of layers with the same expert layout.
struct llama_moe_balance {
    static constexpr int max_tokens = 8;
    int owed = 0; // misses owed to the CPU relative to the configured share

    // The cache sends the most frequently selected misses to the device first.
    // An upload serves all of an expert's rows, but the CPU computes each row.
    int choose(const std::vector<int32_t> & misses, const std::vector<uint32_t> & frequency,
               std::size_t bytes, int tokens, int used, int quota, bool nano_early = false,
               bool * can_skip_upload = nullptr, bool spread_uploads = false) {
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
        const bool nano = nano_early && tokens == 2 && used == 10 && bytes == 3264*1024;
        const auto elapsed_us = [&](int host, int rows) {
            const int copies = count - host;
            if (nano) {
                // Nano MXFP4 on Zen 5 and Ada. Uploads contend for host bandwidth. Repeated rows reuse weights.
                const int gpu = std::max(copies ? 305 : 285, 12 + 131*copies);
                if (spread_uploads && count < used) {
                    // The first copy can overlap cached work. Charge more for a burst when the CPU owes work.
                    const int cpu = 54*rows - 14*(rows - host) + 26*copies;
                    const int burst = 8*std::clamp(owed, 0, 3)*std::max(0, copies - 1);
                    const int transfer = (owed >= 8 ? 8 : 2)*copies;
                    return (float) (std::max(cpu, gpu) + burst + transfer);
                }
                // Keep the reuse credit for larger batches of misses.
                const int cpu = 48*rows - 14*(rows - host) + 42*copies;
                return (float) (std::max(cpu, gpu) - 5*copies);
            }
            return std::max(cpu_row*rows, device + upload*copies);
        };
        float cost = elapsed_us(0, 0);
        for (int n = 1; n <= tokens; ++n) {
            for (int j = 0; j < hist[n]; ++j) {
                ++host;
                rows += n;
                const float elapsed = elapsed_us(host, rows);
                if (elapsed < cost) {
                    best = host;
                    cost = elapsed;
                }
            }
        }

        // Move at most one token's worth of work across windows. Repay it on later calls.
        const bool prefer_cpu = best == count;
        const int target = owed + quota;
        best = std::clamp(std::clamp(best, target - used, target + used), 0, count);
        owed = target - best;

        // Nano mode 3 can waive one quota-forced upload when the CPU work fits under the GPU work.
        // Require a new upload in this layer before each bypass.
        if (nano && can_skip_upload && best < count) {
            if (*can_skip_upload && prefer_cpu && best + 1 == count && rows <= 5) {
                *can_skip_upload = false;
                return count;
            }
            *can_skip_upload = true;
        }
        return best;
    }
};

// FlashNext IQ3_S. Replay of captured routes estimates the time saved by one more slot in each pool.
// Keep the proportional plan for other layouts or when a transfer would take too much of a pool.
template<class Group, class Size>
bool llama_moe_balance_slots(std::vector<Group> & groups, Size alloc_size) {
    static constexpr struct {
        int32_t     first;
        std::size_t layers;
        std::size_t bytes;
        int32_t     delta;
    } profile[] = {
        // first layer, layer count, bytes per expert, change in slots
        {  0, 14, 2176000,  64 },
        {  1,  5, 1510400,  10 },
        {  2, 15, 1971200, -28 },
        { 12,  3, 1715200,  18 },
        { 17,  9, 2329600, -90 },
        { 21,  1, 1868800,  22 },
        { 47,  1, 2662400,  14 },
    };
    if (groups.size() != std::size(profile)) {
        return false;
    }

    std::size_t before = 0;
    std::size_t after  = 0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto & g = groups[i];
        const auto & p = profile[i];
        if (g.layers.size() != p.layers || g.layers.front() != p.first ||
                alloc_size(g, 1) - alloc_size(g, 0) != p.bytes ||
                g.n_slots < 3*std::abs(p.delta) || g.n_slots + p.delta > int32_t(p.layers)*512) {
            return false;
        }
        before += alloc_size(g, g.n_slots);
        after  += alloc_size(g, g.n_slots + p.delta);
    }

    // Count alignment, scales and guard slots before changing any bank.
    if (after > before) {
        return false;
    }
    for (std::size_t i = 0; i < groups.size(); ++i) {
        groups[i].n_slots += profile[i].delta;
    }
    return true;
}
