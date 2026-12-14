#include "llama-moe-balance.h"

#include <cstdio>
#include <random>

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

static bool test_quota() {
    constexpr int used = 10;
    std::mt19937 rng(324987);
    for (int pct : { 1, 20, 50, 80, 99 }) {
        llama_moe_balance policy;
        int total = 0;
        int host = 0;
        for (int step = 0; step < 4096; ++step) {
            const int tokens = 2 + rng()%7;
            int left = tokens*used;
            std::vector<int32_t> misses;
            std::vector<uint32_t> frequency(512);
            while (left > 0) {
                const int id = (int) misses.size()*5;
                const int visits = 1 + rng()%std::min(left, tokens);
                misses.push_back(id);
                frequency[id] = visits;
                left -= visits;
            }
            const int count = (int) misses.size();
            const int quota = (total + count)*pct/100 - total*pct/100;
            const int actual = policy.choose(misses, frequency, 2*1024*1024, tokens, used, quota);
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

int main() {
    if (!test_cost() || !test_quota()) {
        fprintf(stderr, "MoE balancing test failed\n");
        return 1;
    }
    return 0;
}
