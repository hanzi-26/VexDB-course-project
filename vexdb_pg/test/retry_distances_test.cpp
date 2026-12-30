// Standalone unit test. Build with -std=c++17 -I vexdb_pg/include.
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <cmath>

using uint32 = std::uint32_t;
static void *palloc0(size_t bytes) { return std::calloc(1, bytes); }
#include "graph_index/retry_distances.h"

int main()
{
    static_assert(sizeof(RetryDistances::Slot) == 8);
    for (bool reuse : {false, true}) {
        RetryDistances c;
        c.init(999999, reuse);
        assert(c.capacity == 32768);
        size_t calls = 0;
        auto score = [&](uint32 id, float v) {
            return c.distance(id, [&] { ++calls; return v; });
        };
        assert(score(0, 5) == 5);
        assert(score(32768, 7) == 7);
        assert(std::signbit(score(1, -0.0f)));
        c.collecting = false;
        assert(score(0, 5) == 5);  // collision must miss
        assert(score(32768, 7) == 7);  // retry misses do not evict
        assert(std::signbit(score(1, -0.0f)));
        assert(score(2, 9) == 9);
        assert(score(UINT32_MAX, 4) == 4);  // empty tag must never match
        assert(c.initial_calls == 3 && c.retry_calls == 5 && c.matches == 2);
        assert(calls == (reuse ? 6 : 8));
        std::free(c.slots);
        c = {};
        c.init(3, reuse);
        assert(c.capacity == 4 && c.collecting && !c.matches && !c.retry_calls);
        assert(score(1, 12) == 12);
        c.collecting = false;
        assert(score(1, 12) == 12);
        std::free(c.slots);
    }
}
