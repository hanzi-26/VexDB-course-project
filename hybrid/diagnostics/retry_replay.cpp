// Standalone, single-layer best-first replay, NOT the PostgreSQL graph index.
// Shares the actual distance reuse implementation. No PG allocator is linked.
#include <cstdint>
#include <cstdlib>
#include <queue>
#include <functional>
#include <vector>
#include <utility>
using uint32 = std::uint32_t;
static void *palloc0(size_t bytes) { return std::calloc(1, bytes); }
#include "graph_index/retry_distances.h"

using Hit = std::pair<float,int>;
extern "C" int replay(const float *docs, const int *neighbors, int n, int dim, int degree,
                      int entry, const float *query, int mode, int rounds,
                      int *ids, float *distances, uint64_t *stats)
{
    RetryDistances table;
    if (mode) table.init(n, mode == 2);
    uint64_t actual = 0;
    int offset = 0;
    for (int round = 0; round < rounds; ++round) {
        const size_t width = round ? 200 : 100;
        table.collecting = !round;
        std::priority_queue<Hit> best;
        std::priority_queue<Hit, std::vector<Hit>, std::greater<Hit>> frontier;
        std::vector<unsigned char> visited(n);
        auto visit = [&](int id) {
            if (visited[id]) return;
            visited[id] = 1;
            auto compute = [&] {
                ++actual;
                const float *v = docs + size_t(id)*dim;
                float sums[8] = {};
                for (int i = 0; i < dim; i += 8)
                    for (int j = 0; j < 8; ++j) sums[j] += query[i+j]*v[i+j];
                float dot = 0;
                for (float s : sums) dot += s;
                return 1.0f - dot;
            };
            Hit h(mode ? table.distance(id, compute) : compute(), id);
            if (best.size() < width || h < best.top()) {
                best.push(h);
                frontier.push(h);
                if (best.size() > width) best.pop();
            }
        };
        visit(entry);
        while (!frontier.empty()) {
            Hit h = frontier.top();
            frontier.pop();
            if (best.size() == width && h > best.top()) break;
            for (int j = 0; j < degree; ++j) {
                int id = neighbors[h.second*degree+j];
                if (id < 0) break;
                visit(id);
            }
        }
        offset += int(best.size());
        int pos = offset;
        while (!best.empty()) {
            ids[--pos] = best.top().second;
            distances[pos] = best.top().first;
            best.pop();
        }
    }
    stats[0] = actual;
    stats[1] = table.initial_calls;
    stats[2] = table.retry_calls;
    stats[3] = table.matches;
    stats[4] = table.capacity * sizeof(RetryDistances::Slot);
    std::free(table.slots);
    return offset;
}
