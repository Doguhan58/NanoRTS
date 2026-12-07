#pragma once

#include <cstdint>

namespace nanorts::classic::astar {

constexpr int32_t kAbsent = -1;
constexpr int32_t kUnfinished = -1;
constexpr int32_t kUp = 0;
constexpr int32_t kRight = 1;
constexpr int32_t kDown = 2;
constexpr int32_t kLeft = 3;

constexpr uint8_t kUnseen = 0;
constexpr uint8_t kBlocked = 1;
constexpr uint8_t kSeen = 2;
constexpr uint8_t kPocket = 3;

constexpr int kScratchBytesPerCell = 3 * sizeof(int16_t) + sizeof(uint8_t);
constexpr int kCutBudget = 32;
constexpr int kCutRange = 3;
constexpr int kPocketCap = 16;

constexpr uint8_t kStepBits = 3;
constexpr uint8_t kSeenBit = 4;
constexpr uint8_t kFree = 8;
constexpr uint16_t kEnd = 0xffff;
constexpr int kCompactBytesPerCell = sizeof(uint16_t) + sizeof(uint8_t);
constexpr int64_t kAlignment = 16;
constexpr int kMaxSide = 255;
constexpr uint8_t kTagStep = kStepBits + 1;
constexpr uint8_t kLastTag = 256 - kTagStep;

__host__ __device__ constexpr int64_t aligned(int64_t bytes) {
    return (bytes + kAlignment - 1) / kAlignment * kAlignment;
}

__host__ __device__ constexpr int64_t compact_bytes(int64_t cells) {
    return aligned(2 * cells) + cells;
}

struct Path {
    int32_t found;
    int32_t step;
    int32_t distance;
    int32_t pops;
};

struct Scratch {
    int16_t* top;
    int16_t* below;
    int16_t* parent;
    uint8_t* seen;

    __device__ static Scratch carve(void* shared, int cells) {
        int16_t* halves = static_cast<int16_t*>(shared);
        return Scratch{halves, halves + cells, halves + 2 * cells, reinterpret_cast<uint8_t*>(halves + 3 * cells)};
    }

    __device__ void clear(int cell, bool free) {
        top[cell] = -1;
        seen[cell] = free ? kUnseen : kBlocked;
    }

    __device__ void push(int stack, int cell, int from) {
        seen[cell] = kSeen;
        parent[cell] = static_cast<int16_t>(from);
        below[cell] = top[stack];
        top[stack] = static_cast<int16_t>(cell);
    }
};

struct CompactScratch {
    static constexpr bool kOffBoardAsPopped = false;
    uint16_t* link;
    uint8_t* state;

    __device__ static CompactScratch carve(void* shared, int cells) {
        char* bytes = static_cast<char*>(shared);
        return CompactScratch{reinterpret_cast<uint16_t*>(bytes), reinterpret_cast<uint8_t*>(bytes + aligned(2 * cells))};
    }

    __device__ void clear_seen(int cells) {
        constexpr uint32_t kKept = ~(0x01010101u * kSeenBit);
        uint4* words = reinterpret_cast<uint4*>(state);
        const int whole = cells / static_cast<int>(sizeof(uint4));

        for (int at = threadIdx.x; at < whole; at += blockDim.x) {
            uint4 word = words[at];
            word.x &= kKept;
            word.y &= kKept;
            word.z &= kKept;
            word.w &= kKept;
            words[at] = word;
        }

        for (int cell = whole * static_cast<int>(sizeof(uint4)) + threadIdx.x; cell < cells; cell += blockDim.x) {
            state[cell] &= static_cast<uint8_t>(~kSeenBit);
        }
    }

    __device__ uint8_t look(int cell) const {
        return state[cell];
    }

    __device__ uint8_t outside() const {
        return kSeenBit;
    }

    __device__ bool open(uint8_t was) const {
        return (was & (kSeenBit | kFree)) == kFree;
    }

    __device__ void mark_start(int cell) {
        state[cell] |= kSeenBit;
    }

    __device__ uint8_t first_step(int cell) const {
        return state[cell] & kStepBits;
    }

    __device__ void mark(int cell, uint8_t was, uint8_t step) {
        state[cell] = static_cast<uint8_t>((was & ~kStepBits) | kSeenBit | step);
    }
};

template <typename Free>
struct StampedScratch {
    static constexpr bool kOffBoardAsPopped = true;
    uint16_t* link;
    uint8_t* stamp;
    Free is_free;
    uint8_t tag;

    __device__ uint8_t look(int cell) const {
        return static_cast<uint8_t>(((stamp[cell] & ~kStepBits) != tag) & is_free(cell));
    }

    __device__ bool open(uint8_t was) const {
        return was != 0;
    }

    __device__ void mark_start(int cell) {
        stamp[cell] = tag;
    }

    __device__ uint8_t first_step(int cell) const {
        return stamp[cell] & kStepBits;
    }

    __device__ void mark(int cell, uint8_t, uint8_t step) {
        stamp[cell] = static_cast<uint8_t>(tag | step);
    }

    __device__ uint8_t kind(int cell) const {
        const uint8_t was = stamp[cell];

        if (was == kPocket) {
            return kPocket;
        }

        if ((was & ~kStepBits) == tag) {
            return kSeen;
        }

        return is_free(cell) ? kUnseen : kBlocked;
    }

    __device__ void mark_pocket(int cell) {
        stamp[cell] = kPocket;
    }

    __device__ void unmark_pocket(int cell) {
        stamp[cell] = 0;
    }
};

template <typename Free>
__device__ inline StampedScratch<Free> stamped(uint16_t* link, uint8_t* stamp, uint8_t tag, Free is_free) {
    return StampedScratch<Free>{link, stamp, is_free, tag};
}

template <bool Global = false>
__device__ __noinline__ inline void clear_stamps(uint8_t* stamp, int cells, int first, int stride) {
    const int misaligned = static_cast<int>(reinterpret_cast<uintptr_t>(stamp) % kAlignment);
    const int head = misaligned == 0 ? 0 : min(cells, static_cast<int>(kAlignment) - misaligned);
    uint4* words = reinterpret_cast<uint4*>(stamp + head);
    const int whole = (cells - head) / static_cast<int>(sizeof(uint4));

    for (int cell = first; cell < head; cell += stride) {
        stamp[cell] = 0;
    }

    for (int at = first; at < whole; at += stride) {
        words[at] = uint4{0u, 0u, 0u, 0u};
    }

    for (int cell = head + whole * static_cast<int>(sizeof(uint4)) + first; cell < cells; cell += stride) {
        stamp[cell] = 0;
    }
}

template <bool Global = false>
__device__ inline uint8_t next_tag(uint8_t tag, uint8_t* stamp, int cells, int first, int stride) {
    if (tag != kLastTag) {
        return static_cast<uint8_t>(tag + kTagStep);
    }

    clear_stamps<Global>(stamp, cells, first, stride);
    return kTagStep;
}

__device__ inline int floor_mod(int value, int width) {
    const int remainder = value % width;
    return remainder < 0 ? remainder + width : remainder;
}

__device__ inline int floor_div(int value, int width) {
    return (value - floor_mod(value, width)) / width;
}

__device__ inline int manhattan(int x, int y, int target_x, int target_y) {
    return abs(x - target_x) + abs(y - target_y);
}

__device__ inline bool unreachable(Scratch& s, int target_x, int target_y, int squared_range, int width, int height) {
    if (squared_range < 0 || squared_range > kCutRange * kCutRange) {
        return false;
    }

    const int reach = squared_range >= 9 ? 3 : squared_range >= 4 ? 2 : squared_range >= 1 ? 1 : 0;
    const int side = 2 * reach + 1;
    int16_t pocket[kPocketCap];
    int size = 0;
    bool closed = true;

#pragma unroll 1
    for (int at = 0; closed && at < side * side; ++at) {
        const int dy = at / side - reach;
        const int dx = at % side - reach;
        const int x = target_x + dx;
        const int y = target_y + dy;
        const int cell = y * width + x;

        if (dx * dx + dy * dy > squared_range || x < 0 || x >= width || y < 0 || y >= height || s.seen[cell] == kBlocked) {
            continue;
        }

        closed = s.seen[cell] == kUnseen && size < kPocketCap;

        if (closed) {
            s.seen[cell] = kPocket;
            pocket[size++] = static_cast<int16_t>(cell);
        }
    }

#pragma unroll 1
    for (int edge = 0; closed && edge < 4 * size; ++edge) {
        const int from = pocket[edge >> 2];
        const int direction = edge & 3;
        const int y = from / width;
        const int next_x = from - y * width + (direction == kRight) - (direction == kLeft);
        const int next_y = y + (direction == kDown) - (direction == kUp);
        const int next = next_y * width + next_x;

        if (next_x < 0 || next_x >= width || next_y < 0 || next_y >= height || s.seen[next] == kBlocked || s.seen[next] == kPocket) {
            continue;
        }

        closed = s.seen[next] == kUnseen && size < kPocketCap;

        if (closed) {
            s.seen[next] = kPocket;
            pocket[size++] = static_cast<int16_t>(next);
        }
    }

#pragma unroll 1
    for (int at = 0; at < size; ++at) {
        s.seen[pocket[at]] = kUnseen;
    }

    return closed;
}

template <bool kCut = false>
__device__ inline Path search(Scratch& s, int start, int target, int range, int width, int height) {
    const int cells = width * height;

    if (start < 0 || start >= cells) {
        return Path{0, kAbsent, kAbsent, 0};
    }

    const int target_x = floor_mod(target, width);
    const int target_y = floor_div(target, width);
    const int squared_range = static_cast<int>(static_cast<uint32_t>(range) * static_cast<uint32_t>(range));
    s.push(0, start, start);
    int lowest = 0;
    int open = 1;
    int pops = 0;

    while (open > 0) {
        ++pops;

        while (s.top[lowest] == -1) {
            ++lowest;
        }

        const int pos = s.top[lowest];
        s.top[lowest] = s.below[pos];
        --open;
        const int y = pos / width;
        const int x = pos - y * width;
        const int dx = x - target_x;
        const int dy = y - target_y;

        if (dx * dx + dy * dy <= squared_range) {
            int at = pos;
            int above = s.parent[pos];
            int last = at;
            int distance = 0;

            while (above != at) {
                last = at;
                at = above;
                above = s.parent[at];
                ++distance;
            }

            int32_t step = kAbsent;

            if (last == at + width) {
                step = kDown;
            } else if (last == at - 1) {
                step = kLeft;
            } else if (last == at - width) {
                step = kUp;
            } else if (last == at + 1) {
                step = kRight;
            }

            return Path{1, step, distance, pops};
        }

        if (kCut && pops == kCutBudget && unreachable(s, target_x, target_y, squared_range, width, height)) {
            return Path{0, kAbsent, kAbsent, pops};
        }

        const int h = manhattan(x, y, target_x, target_y);
        const bool up = y > 0 && s.seen[pos - width] == kUnseen;
        const bool right = x < width - 1 && s.seen[pos + 1] == kUnseen;
        const bool down = y < height - 1 && s.seen[pos + width] == kUnseen;
        const bool left = x > 0 && s.seen[pos - 1] == kUnseen;

        if (up) {
            s.push(lowest + (1 + manhattan(x, y - 1, target_x, target_y) - h) / 2, pos - width, pos);
            ++open;
        }

        if (right) {
            s.push(lowest + (1 + manhattan(x + 1, y, target_x, target_y) - h) / 2, pos + 1, pos);
            ++open;
        }

        if (down) {
            s.push(lowest + (1 + manhattan(x, y + 1, target_x, target_y) - h) / 2, pos + width, pos);
            ++open;
        }

        if (left) {
            s.push(lowest + (1 + manhattan(x - 1, y, target_x, target_y) - h) / 2, pos - 1, pos);
            ++open;
        }
    }

    return Path{0, kAbsent, kAbsent, pops};
}

__device__ inline Path search_unless_cut(Scratch& s, int start, int target, int range, int width, int height) {
    return search<true>(s, start, target, range, width, height);
}

template <typename Free>
__device__ inline bool unreachable(StampedScratch<Free>& s, int target_x, int target_y, int squared_range, int width, int height) {
    if (squared_range < 0 || squared_range > kCutRange * kCutRange) {
        return false;
    }

    const int reach = squared_range >= 9 ? 3 : squared_range >= 4 ? 2 : squared_range >= 1 ? 1 : 0;
    const int side = 2 * reach + 1;
    int16_t pocket[kPocketCap];
    int size = 0;
    bool closed = true;

#pragma unroll 1
    for (int at = 0; closed && at < side * side; ++at) {
        const int dy = at / side - reach;
        const int dx = at % side - reach;
        const int x = target_x + dx;
        const int y = target_y + dy;
        const int cell = y * width + x;

        if (dx * dx + dy * dy > squared_range || x < 0 || x >= width || y < 0 || y >= height) {
            continue;
        }

        const uint8_t kind = s.kind(cell);

        if (kind == kBlocked) {
            continue;
        }

        closed = kind == kUnseen && size < kPocketCap;

        if (closed) {
            s.mark_pocket(cell);
            pocket[size++] = static_cast<int16_t>(cell);
        }
    }

#pragma unroll 1
    for (int edge = 0; closed && edge < 4 * size; ++edge) {
        const int from = pocket[edge >> 2];
        const int direction = edge & 3;
        const int y = from / width;
        const int next_x = from - y * width + (direction == kRight) - (direction == kLeft);
        const int next_y = y + (direction == kDown) - (direction == kUp);
        const int next = next_y * width + next_x;

        if (next_x < 0 || next_x >= width || next_y < 0 || next_y >= height) {
            continue;
        }

        const uint8_t kind = s.kind(next);

        if (kind == kBlocked || kind == kPocket) {
            continue;
        }

        closed = kind == kUnseen && size < kPocketCap;

        if (closed) {
            s.mark_pocket(next);
            pocket[size++] = static_cast<int16_t>(next);
        }
    }

#pragma unroll 1
    for (int at = 0; at < size; ++at) {
        s.unmark_pocket(pocket[at]);
    }

    return closed;
}

__device__ inline uint32_t packed(int x, int y) {
    return static_cast<uint32_t>(y) << 8 | static_cast<uint32_t>(x);
}

__device__ inline int32_t named_step(int direction, int width) {
    const int offset = direction == kUp ? -width : direction == kRight ? 1 : direction == kDown ? width : -1;

    if (offset == width) {
        return kDown;
    }

    if (offset == -1) {
        return kLeft;
    }

    if (offset == -width) {
        return kUp;
    }

    return kRight;
}

template <typename Cells>
__device__ inline void push(Cells& s, int cell, uint32_t at, uint8_t was, uint8_t step, bool farther, uint32_t& current, uint32_t& following) {
    s.mark(cell, was, step);

    if (farther) {
        s.link[cell] = static_cast<uint16_t>(following);
        following = at;
    } else {
        s.link[cell] = static_cast<uint16_t>(current);
        current = at;
    }
}

template <bool kCut = false, typename Cells>
__device__ inline Path compact_search(Cells& s, int start, int target, int range, int width, int height) {
    const int cells = width * height;

    if (start < 0 || start >= cells) {
        return Path{0, kAbsent, kAbsent, 0};
    }

    const int target_x = floor_mod(target, width);
    const int target_y = floor_div(target, width);
    const int start_x = floor_mod(start, width);
    const int start_y = floor_div(start, width);
    const int squared_range = static_cast<int>(static_cast<uint32_t>(range) * static_cast<uint32_t>(range));
    const int start_distance = manhattan(start_x, start_y, target_x, target_y);
    s.mark_start(start);
    s.link[start] = kEnd;
    uint32_t current = packed(start_x, start_y);
    uint32_t following = kEnd;
    int lowest = 0;
    int open = 1;
    int pops = 0;

    while (open > 0) {
        ++pops;

        if (current == kEnd) {
            ++lowest;
            current = following;
            following = kEnd;
        }

        const int x = static_cast<int>(current & 0xffu);
        const int y = static_cast<int>(current >> 8);
        const int pos = y * width + x;
        current = s.link[pos];
        --open;
        const int dx = x - target_x;
        const int dy = y - target_y;

        if (dx * dx + dy * dy <= squared_range) {
            const int32_t step = pos == start ? kAbsent : named_step(s.first_step(pos), width);
            return Path{1, step, start_distance + 2 * lowest - manhattan(x, y, target_x, target_y), pops};
        }

        if constexpr (kCut) {
            if (pops == kCutBudget && unreachable(s, target_x, target_y, squared_range, width, height)) {
                return Path{0, kAbsent, kAbsent, pops};
            }
        }

        const bool first = pos == start;
        const uint8_t inherited = s.first_step(pos);
        uint8_t up;
        uint8_t right;
        uint8_t down;
        uint8_t left;

        if constexpr (Cells::kOffBoardAsPopped) {
            up = s.look(y > 0 ? pos - width : pos);
            right = s.look(x < width - 1 ? pos + 1 : pos);
            down = s.look(y < height - 1 ? pos + width : pos);
            left = s.look(x > 0 ? pos - 1 : pos);
        } else {
            up = y > 0 ? s.look(pos - width) : s.outside();
            right = x < width - 1 ? s.look(pos + 1) : s.outside();
            down = y < height - 1 ? s.look(pos + width) : s.outside();
            left = x > 0 ? s.look(pos - 1) : s.outside();
        }

        if (s.open(up)) {
            push(s, pos - width, packed(x, y - 1), up, first ? kUp : inherited, dy <= 0, current, following);
            ++open;
        }

        if (s.open(right)) {
            push(s, pos + 1, packed(x + 1, y), right, first ? kRight : inherited, dx >= 0, current, following);
            ++open;
        }

        if (s.open(down)) {
            push(s, pos + width, packed(x, y + 1), down, first ? kDown : inherited, dy >= 0, current, following);
            ++open;
        }

        if (s.open(left)) {
            push(s, pos - 1, packed(x - 1, y), left, first ? kLeft : inherited, dx <= 0, current, following);
            ++open;
        }
    }

    return Path{0, kAbsent, kAbsent, pops};
}

struct Search {
    int start;
    int target_x;
    int target_y;
    int squared_range;
    int start_distance;
    uint32_t current;
    uint32_t following;
    int lowest;
    int open;
    int pops;
};

template <typename Cells>
__device__ inline Search begin(Cells& s, int start, int target, int range, int width, int height) {
    if (start < 0 || start >= width * height) {
        return Search{start, 0, 0, 0, 0, kEnd, kEnd, 0, 0, 0};
    }

    const int target_x = floor_mod(target, width);
    const int target_y = floor_div(target, width);
    const int start_x = floor_mod(start, width);
    const int start_y = floor_div(start, width);
    const int squared_range = static_cast<int>(static_cast<uint32_t>(range) * static_cast<uint32_t>(range));
    s.mark_start(start);
    s.link[start] = kEnd;
    return Search{start, target_x, target_y, squared_range, manhattan(start_x, start_y, target_x, target_y), packed(start_x, start_y), kEnd, 0, 1, 0};
}

template <typename Cells>
__device__ inline Path advance(Cells& s, Search& at, int width, int height, int budget) {
    while (at.open > 0 && at.pops != budget) {
        ++at.pops;

        if (at.current == kEnd) {
            ++at.lowest;
            at.current = at.following;
            at.following = kEnd;
        }

        const int x = static_cast<int>(at.current & 0xffu);
        const int y = static_cast<int>(at.current >> 8);
        const int pos = y * width + x;
        const uint32_t next = s.link[pos];
        const int dx = x - at.target_x;
        const int dy = y - at.target_y;

        if (dx * dx + dy * dy <= at.squared_range) {
            const int32_t step = pos == at.start ? kAbsent : named_step(s.first_step(pos), width);
            return Path{1, step, at.start_distance + 2 * at.lowest - manhattan(x, y, at.target_x, at.target_y), at.pops};
        }

        at.current = next;
        --at.open;
        const bool first = pos == at.start;
        const uint8_t inherited = s.first_step(pos);
        uint8_t up;
        uint8_t right;
        uint8_t down;
        uint8_t left;

        if constexpr (Cells::kOffBoardAsPopped) {
            up = s.look(y > 0 ? pos - width : pos);
            right = s.look(x < width - 1 ? pos + 1 : pos);
            down = s.look(y < height - 1 ? pos + width : pos);
            left = s.look(x > 0 ? pos - 1 : pos);
        } else {
            up = y > 0 ? s.look(pos - width) : s.outside();
            right = x < width - 1 ? s.look(pos + 1) : s.outside();
            down = y < height - 1 ? s.look(pos + width) : s.outside();
            left = x > 0 ? s.look(pos - 1) : s.outside();
        }

        if (s.open(up)) {
            push(s, pos - width, packed(x, y - 1), up, first ? kUp : inherited, dy <= 0, at.current, at.following);
            ++at.open;
        }

        if (s.open(right)) {
            push(s, pos + 1, packed(x + 1, y), right, first ? kRight : inherited, dx >= 0, at.current, at.following);
            ++at.open;
        }

        if (s.open(down)) {
            push(s, pos + width, packed(x, y + 1), down, first ? kDown : inherited, dy >= 0, at.current, at.following);
            ++at.open;
        }

        if (s.open(left)) {
            push(s, pos - 1, packed(x - 1, y), left, first ? kLeft : inherited, dx <= 0, at.current, at.following);
            ++at.open;
        }
    }

    return Path{at.open > 0 ? kUnfinished : 0, kAbsent, kAbsent, at.pops};
}

template <typename Free>
__device__ inline Path search_unless_cut(StampedScratch<Free>& s, int start, int target, int range, int width, int height) {
    return compact_search<true>(s, start, target, range, width, height);
}

}
