#include "llama-moe-balance.h"

#include <cstdio>
#include <random>

static bool test_qwen4_layouts() {
    ggml_tensor gate = {};
    gate.ne[0] = 2048;
    gate.ne[1] = 512;
    gate.ne[2] = 256;
    gate.ne[3] = 1;
    ggml_tensor up = gate;
    ggml_tensor down = gate;
    std::swap(down.ne[0], down.ne[1]);
    const std::vector<ggml_tensor *> pool = { &gate, &up, &down };

    for (const auto type : { GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S,
                             GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ1_M }) {
        gate.type = up.type = type;
        down.type = GGML_TYPE_IQ3_S;
        if (!llama_moe_qwen4_layout(pool)) {
            return false;
        }
        down.type = GGML_TYPE_IQ3_XXS;
        if (llama_moe_qwen4_layout(pool) != (type == GGML_TYPE_IQ3_S)) {
            return false;
        }
        down.type = GGML_TYPE_IQ2_S;
        if (llama_moe_qwen4_layout(pool) != (type == GGML_TYPE_IQ2_XXS)) {
            return false;
        }
    }
    // GSQ-RCO Q4_K_S has seven pools. Q2_K occurs only with an IQ4_XS down projection.
    for (const auto type : { GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS }) {
        gate.type = up.type = type;
        down.type = GGML_TYPE_IQ4_XS;
        if (!llama_moe_qwen4_layout(pool)) {
            return false;
        }
        down.type = GGML_TYPE_Q4_K;
        if (llama_moe_qwen4_layout(pool) != (type != GGML_TYPE_Q2_K)) {
            return false;
        }
        for (const auto type_down : { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
            down.type = type_down;
            if (llama_moe_qwen4_layout(pool) != (type == GGML_TYPE_Q4_K)) {
                return false;
            }
        }
    }
    for (const auto type : { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        gate.type = up.type = type;
        down.type = GGML_TYPE_Q6_K;
        if (!llama_moe_qwen4_layout(pool)) {
            return false;
        }
        down.type = GGML_TYPE_Q5_K;
        if (llama_moe_qwen4_layout(pool)) {
            return false;
        }
    }
    gate.type = up.type = down.type = GGML_TYPE_Q8_0;
    if (!llama_moe_qwen4_layout(pool)) {
        return false;
    }
    for (auto * tensor : pool) {
        tensor->type = GGML_TYPE_Q4_K;
        if (llama_moe_qwen4_layout(pool)) {
            return false;
        }
        tensor->type = GGML_TYPE_Q8_0;
    }
    gate.type = up.type = GGML_TYPE_IQ4_XS;
    down.type = GGML_TYPE_Q4_K;
    if (llama_moe_qwen4_layout({ &gate, &down })) {
        return false;
    }
    up.type = GGML_TYPE_IQ3_S;
    if (llama_moe_qwen4_layout(pool)) {
        return false;
    }
    up.type = gate.type;
    down.ne[0] = 640;
    return !llama_moe_qwen4_layout(pool);
}

static bool test_nano_layout() {
    ggml_tensor up = {};
    up.type = GGML_TYPE_MXFP4;
    up.ne[0] = 768;
    up.ne[1] = 4096;
    up.ne[2] = 512;
    up.ne[3] = 1;
    ggml_tensor down = up;
    std::swap(down.ne[0], down.ne[1]);
    const std::vector<ggml_tensor *> pool = { &up, &down };
    if (!llama_moe_nano_layout(pool) || llama_moe_nano_layout({ &down, &up }) ||
            llama_moe_nano_layout({ &up }) || llama_moe_nano_layout({ &up, &up, &down }) ||
            llama_moe_nano_layout(pool, true)) {
        return false;
    }
    for (auto * tensor : pool) {
        tensor->type = GGML_TYPE_Q4_K;
        if (llama_moe_nano_layout(pool)) {
            return false;
        }
        tensor->type = GGML_TYPE_MXFP4;
        for (int i = 0; i < 4; ++i) {
            ++tensor->ne[i];
            if (llama_moe_nano_layout(pool)) {
                return false;
            }
            --tensor->ne[i];
        }
    }
    for (auto u : { GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_XXS }) {
        up.type = u;
        for (auto d : { GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ2_S }) {
            down.type = d;
            const bool supported = u != GGML_TYPE_IQ2_XXS || d == GGML_TYPE_IQ2_S;
            if (llama_moe_nano_layout(pool, true) != supported || llama_moe_nano_layout(pool) ||
                    llama_moe_nano_layout({ &down, &up }, true)) {
                return false;
            }
        }
    }
    down.type = GGML_TYPE_MXFP4;
    return !llama_moe_nano_layout(pool, true) && !llama_moe_nano_layout(pool);
}

static bool test_split_slots() {
    struct route { int32_t expert, slot; };
    const int32_t slots[] = { 6, 0, 4, 2, 1 };
    const std::vector<route> cpu = { { 0, -1 } };
    const std::vector<route> fills = { { 1, 0 }, { 3, 2 } };
    int32_t maps[10];
    llama_moe_split_slots(maps, slots, 5, cpu, fills);
    const int32_t expected[] = { -1, -1, -1, 0, 4, -1, -1, 2, 1, -1 };
    if (!std::equal(std::begin(maps), std::end(maps), expected)) {
        return false;
    }

    // The next call reuses the same map with all hits.
    llama_moe_split_slots<route>(maps, slots, 5, {}, {});
    for (int i = 0; i < 5; ++i) {
        if (maps[2*i] != slots[i] || maps[2*i + 1] != -1) {
            return false;
        }
    }
    return true;
}

static bool test_cost() {
    const std::vector<int32_t> misses = { 7, 0, 4, 1, 3, 6 };
    const std::vector<uint32_t> once(8, 1);
    const std::vector<uint32_t> repeated(8, 3);
    constexpr std::size_t mib = 1024*1024;
    llama_moe_balance policy;
    const int single = policy.choose(misses, once, 2*mib, 3, 10, 5);
    const int many   = policy.choose(misses, repeated, 2*mib, 3, 10, 5);
    const int small  = policy.choose(misses, once, mib, 3, 10, 5);
    if (single != 5 || many >= single || small <= single) {
        return false;
    }

    // Single rows, large batches and invalid visit counts use the original quota.
    const int before = policy.owed;
    return policy.choose({}, {}, mib, 3, 10, 0) == 0 &&
           policy.choose(misses, {}, mib, 1, 10, 2) == 2 &&
           policy.choose(misses, {}, mib, 9, 10, 4) == 4 &&
           policy.choose(misses, repeated, mib, 2, 10, 3) == 3 &&
           policy.owed == before;
}

static bool test_nano_iq_budget() {
    struct pool {
        std::vector<ggml_tensor *> ref;
        std::vector<int32_t> layers;
        size_t bytes;
        int32_t n_slots;
    };
    ggml_tensor iq3s = {}, iq3xxs = {}, iq2s = {}, iq2xxs = {};
    iq3s.type   = GGML_TYPE_IQ3_S;
    iq3xxs.type = GGML_TYPE_IQ3_XXS;
    iq2s.type   = GGML_TYPE_IQ2_S;
    iq2xxs.type = GGML_TYPE_IQ2_XXS;
    const std::vector<pool> original = {
        { { &iq3s,   &iq3xxs }, { 3, 7, 12, 13, 14, 15, 17, 19, 22, 24, 25, 29, 34, 36, 37 }, 2555904, 1000 },
        { { &iq2xxs, &iq2s   }, { 4 },          1818624, 119 },
        { { &iq3xxs, &iq2s   }, { 5, 32 },      2211840, 239 },
        { { &iq3xxs, &iq3xxs }, { 8, 10, 23 },  2408448, 359 },
        { { &iq3xxs, &iq3s   }, { 9 },          2555904, 119 },
        { { &iq3s,   &iq2s   }, { 18, 30, 33 }, 2359296, 359 },
        { { &iq3s,   &iq3s   }, { 20, 27, 28 }, 2703360, 359 },
    };
    auto size = [](const pool & p, int32_t n) { return p.bytes*(n + 1); };
    auto groups = original;
    if (!llama_moe_nano_iq_slots(groups, size)) {
        return false;
    }
    const int32_t expected[] = { 860, 239, 279, 459, 179, 259, 319 };
    size_t before = 0;
    size_t after  = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].n_slots != expected[i]) {
            return false;
        }
        before += size(original[i], original[i].n_slots);
        after  += size(groups[i], groups[i].n_slots);
    }

    auto fallback = [](std::vector<pool> pools, auto bytes) {
        const auto saved = pools;
        return !llama_moe_nano_iq_slots(pools, bytes) &&
               std::equal(pools.begin(), pools.end(), saved.begin(), [](const pool & a, const pool & b) {
                   return a.n_slots == b.n_slots;
               });
    };
    groups = original;
    std::swap(groups[0].ref, groups[4].ref);
    if (after > before || !fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups[0].layers.back() = 38;
    if (!fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups[4].n_slots = 79;
    if (!fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups[5].n_slots = 299;
    if (!fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups[1].n_slots = 400;
    if (!fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups.pop_back();
    return fallback(groups, size) && fallback(original, [&](const pool & p, int32_t n) {
        return size(p, n) + (p.layers.front() == 4 && n > 200 ? 2*1024*1024 : 0);
    });
}

static bool test_nano_borrow() {
    if (llama_moe_nano_borrow(15, 860, 747, 0.85f, true) != 9 ||
        llama_moe_nano_borrow(15, 860, 747, 0.90f, true) != 9 ||
        llama_moe_nano_borrow(15, 860, 747, 0.91f, true) != 0 ||
        llama_moe_nano_borrow(15, 571, 873, 0.90f, true) != 10 ||
        llama_moe_nano_borrow(15, 400, 550, 0.90f, true) != 0 ||
        llama_moe_nano_borrow(15, 860, 747, 0.75f, true) != 0 ||
        llama_moe_nano_borrow(15, 860, 747, 0.90f) != 0 ||
        llama_moe_nano_borrow(28, 1898, 461, 0.825f) != 8 ||
        llama_moe_nano_borrow(28, 1506, 650, 0.825f) != 11 ||
        llama_moe_nano_borrow(28, 1200, 454, 0.825f) != 0 ||
        llama_moe_nano_borrow(28, 2000, 128, 0.825f) != 0 ||
        llama_moe_nano_borrow(28, 1898, 461, 0.25f) != 0 ||
        llama_moe_nano_borrow(28, 1898, 461, 0.95f) != 0 ||
        llama_moe_nano_borrow(27, 1898, 461, 0.825f) != 0) {
        return false;
    }

    // A class 2 expert that is three times older loses only under the recency policy.
    return llama_moe_eviction_score(30, 2, false) < llama_moe_eviction_score(10, 0, false) &&
           llama_moe_eviction_score(30, 2, true) > llama_moe_eviction_score(10, 0, true) &&
           llama_moe_eviction_score(20, 2, true) == llama_moe_eviction_score(10, 0, true);
}

static bool test_nano_cost() {
    const std::vector<int32_t> misses = { 0, 1, 2, 3, 4, 5 };
    const std::vector<uint32_t> once(6, 1);
    const std::vector<uint32_t> twice(6, 2);
    auto choose = [&](const std::vector<uint32_t> & freq, int kib, int tokens, bool nano) {
        return llama_moe_balance{}.choose(misses, freq, kib*1024, tokens, 10, 4, nano);
    };
    return choose(once, 3264, 2, true) == 6 && choose(twice, 3264, 2, true) < 6 &&
           choose(once, 3264, 2, false) < 6 &&
           choose(once, 3264, 3, true) == choose(once, 3264, 3, false) &&
           choose(once, 2048, 2, true) == choose(once, 2048, 2, false);
}

static bool test_nano_bursts() {
    auto uploads = [](int count, int repeated, int owed, bool spread) {
        std::vector<int32_t> misses;
        std::vector<uint32_t> frequency;
        for (int i = 0; i < count; ++i) {
            misses.push_back(i);
            frequency.push_back(i < repeated ? 2 : 1);
        }
        llama_moe_balance policy;
        policy.owed = owed;
        return count - policy.choose(misses, frequency, 3264*1024, 2, 10, count - 2, true, nullptr, spread);
    };

    // One upload relieves a busy CPU or replaces two uploads when two experts repeat.
    if (uploads(6, 0, 0, false) != 0 || uploads(6, 0, 0, true) != 1 ||
            uploads(5, 2, 0, false) != 2 || uploads(5, 2, 0, true) != 1) {
        return false;
    }
    // Positive debt leaves more work for the CPU. A full token of misses keeps the original costs.
    return uploads(9, 0, 0, true) == 3 && uploads(9, 0, 3, true) == 2 && uploads(9, 0, 8, true) == 1 &&
           uploads(10, 0, 8, true) == uploads(10, 0, 8, false);
}

static bool test_nano_bypass() {
    const std::vector<int32_t> misses = { 0, 1, 2, 3 };
    const std::vector<uint32_t> five = { 1, 2, 1, 1 };
    const std::vector<uint32_t> six  = { 2, 2, 1, 1 };
    llama_moe_balance policy;
    policy.owed = -10;
    bool a = false;
    bool b = false;
    auto choose = [&](bool * layer) {
        return policy.choose(misses, five, 3264*1024, 2, 10, 3, true, layer);
    };

    // At the quota limit the normal policy must upload one expert. Each layer earns its own bypass.
    if (choose(nullptr) != 3 || choose(&a) != 3 || !a || choose(&b) != 3 || !b ||
            choose(&a) != 4 || a || !b || choose(&a) != 3 || !a || policy.owed != -10) {
        return false;
    }
    if (policy.choose(misses, six, 3264*1024, 2, 10, 3, true, &a) != 3 || !a ||
            policy.choose(misses, five, 3264*1024, 2, 10, 2, true, &a) != 2 || !a ||
            policy.choose(misses, five, 3264*1024, 2, 10, 4, true, &a) != 4 || !a) {
        return false;
    }
    auto fallback = [&](int kib, int tokens, int used, bool nano) {
        llama_moe_balance ref;
        ref.owed = -used;
        auto test = ref;
        bool credit = false;
        const int expected = ref.choose(misses, five, kib*1024, tokens, used, 3, nano);
        return test.choose(misses, five, kib*1024, tokens, used, 3, nano, &credit) == expected &&
               test.owed == ref.owed && !credit;
    };
    return fallback(2048, 2, 10, true) && fallback(3264, 3, 10, true) &&
           fallback(3264, 2, 8, true) && fallback(3264, 2, 10, false);
}

static bool test_quota(int used, int experts, std::size_t bytes, bool nano = false, bool spread = false) {
    std::mt19937 rng(324987);
    for (int pct : { 1, 20, 50, 80, 95, 99 }) {
        llama_moe_balance policy;
        int total = 0;
        int host = 0;
        for (int step = 0; step < 4096; ++step) {
            const int tokens = spread ? 2 : 2 + rng()%7;
            int left = spread ? 1 + rng()%(tokens*used) : tokens*used;
            std::vector<int32_t> misses;
            std::vector<uint32_t> frequency(experts);
            while (left > 0) {
                const int id = (int) misses.size()*5 % experts;
                const int visits = 1 + rng()%std::min(left, tokens);
                misses.push_back(id);
                frequency[id] = visits;
                left -= visits;
            }
            const int count = (int) misses.size();
            const int quota = (total + count)*pct/100 - total*pct/100;
            const int actual = policy.choose(misses, frequency, bytes, tokens, used, quota, nano, nullptr, spread);
            total += count;
            host += actual;
            if (actual < 0 || actual > count || policy.owed != total*pct/100 - host ||
                    policy.owed < -used || policy.owed > used) {
                return false;
            }
        }
    }
    return true;
}

static bool test_layer_budget() {
    struct pool {
        std::vector<int32_t> layers;
        std::size_t bytes;
        int32_t n_slots;
    };
    const std::vector<pool> original = {
        { { 0, 7, 14, 16, 18, 22, 31, 33, 37, 38, 41, 42, 43, 46 }, 2176000, 322 },
        { { 1, 8, 10, 13, 36 }, 1510400, 394 },
        { { 2, 3, 4, 5, 6, 9, 11, 15, 19, 23, 24, 26, 32, 34, 39 }, 1971200, 1184 },
        { { 12, 20, 30 }, 1715200, 236 },
        { { 17, 25, 27, 28, 29, 35, 40, 44, 45 }, 2329600, 710 },
        { { 21 }, 1868800, 78 },
        { { 47 }, 2662400, 78 },
    };
    auto size = [](const pool & p, int32_t n) { return p.bytes*(n + 1); };
    auto groups = original;
    if (!llama_moe_balance_slots(groups, size)) {
        return false;
    }
    const int32_t expected[] = { 386, 404, 1156, 254, 620, 100, 92 };
    std::size_t before = 0;
    std::size_t after = 0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        if (groups[i].n_slots != expected[i]) {
            return false;
        }
        before += size(original[i], original[i].n_slots);
        after  += size(groups[i], groups[i].n_slots);
    }
    auto fallback = [](std::vector<pool> test, auto bytes) {
        const auto saved = test;
        return !llama_moe_balance_slots(test, bytes) &&
               std::equal(test.begin(), test.end(), saved.begin(), [](const pool & a, const pool & b) {
                   return a.n_slots == b.n_slots;
               });
    };
    groups = original;
    groups[4].n_slots = 95;
    if (after > before || !fallback(groups, size)) {
        return false;
    }
    groups = original;
    groups.back().n_slots = 510;
    if (!fallback(groups, size)) {
        return false;
    }
    groups = original;
    ++groups.back().bytes;
    if (!fallback(groups, size)) {
        return false;
    }
    groups.pop_back();
    return fallback(groups, size) && fallback(original, [&](const pool & p, int32_t n) {
        return size(p, n) + (p.layers.front() == 0 && n > 360 ? 2*1024*1024 : 0);
    });
}

int main() {
    if (!test_qwen4_layouts() || !test_nano_layout() || !test_split_slots() || !test_cost() || !test_quota(10, 512, 2048*1024) ||
            !test_nano_iq_budget() || !test_nano_cost() || !test_nano_bypass() || !test_nano_borrow() || !test_quota(10, 512, 3264*1024, true) ||
            !test_nano_bursts() || !test_quota(10, 512, 3264*1024, true, true) ||
            !test_quota(10, 512, 3264*1024) || !test_quota(8, 256, 1320*1024) ||
            !test_quota(8, 256, 856*1024) || !test_quota(8, 256, 3264*1024) || !test_layer_budget()) {
        fprintf(stderr, "MoE balancing test failed\n");
        return 1;
    }
    // Nano IQ3_S has seven pairs of up/down tensors, with two pairs sharing the same byte count.
    for (int kib : { 1776, 2160, 2304, 2352, 2496, 2640 }) {
        if (!test_quota(10, 512, kib*1024)) {
            return 1;
        }
    }
    // Combined gate, up and down bytes per expert in the seven Q4_K_S pools.
    for (const int kib : { 1216, 1424, 1456, 1632, 1664, 1696, 1728 }) {
        if (!test_quota(8, 256, kib*1024)) {
            fprintf(stderr, "MoE quota test failed for %d KiB experts\n", kib);
            return 1;
        }
    }
    return 0;
}
