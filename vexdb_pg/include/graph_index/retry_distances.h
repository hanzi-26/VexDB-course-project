#pragma once

// One ordered scan, one query vector, one raw distance function. Only the
// initial round writes slots. Collisions evict a value, never alias two IDs.
// The scan temporary context owns the table, including on ERROR and rescan.
struct RetryDistances {
    struct Slot {
        uint32 tag;  // id+1, zero means empty
        float distance;
    };
    static constexpr uint32 max_slots = 32768;
    Slot *slots = nullptr;
    uint32 capacity = 0;
    bool collecting = true;
    bool reuse = false;
    size_t initial_calls = 0, retry_calls = 0, matches = 0;

    void init(size_t nodes, bool enable_reuse)
    {
        capacity = 1;
        while (capacity < nodes && capacity < max_slots) capacity *= 2;
        slots = static_cast<Slot *>(palloc0(sizeof(Slot) * capacity));
        reuse = enable_reuse;
    }

    template<class Compute>
    float distance(uint32 id, Compute compute)
    {
        Slot &slot = slots[id & (capacity - 1)];
        if (collecting) {
            ++initial_calls;
            const float d = compute();
            slot = {id + 1, d};
            return d;
        }
        ++retry_calls;
        if (slot.tag && slot.tag == id + 1) {
            ++matches;
            if (reuse) return slot.distance;
        }
        return compute();
    }
};
