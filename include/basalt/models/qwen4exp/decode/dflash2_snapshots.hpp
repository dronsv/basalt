#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <list>
#include <memory>
#include <vector>

namespace basalt::core {

// The contiguous suffix proven by target commits. Never count speculative writes.
// The extra 64 ring cells cover draft/rejected rows outside this suffix.
struct DraftSpan {
    int64_t lo = 0, hi = 0;
    void append(int64_t pos, int64_t n, int64_t window) {
        if (n <= 0) return;
        if (pos < lo || pos > hi) lo = pos;
        hi = pos + n;
        lo = std::max(lo, hi - window);
    }
    void mount(int64_t pos) {
        if (pos < lo || pos > hi) lo = pos;
        hi = pos;
    }
};

// Copy only live rows. All K/V planes have the same pitch in one device allocation.
template<class Copy>
bool draft_stripes(DraftSpan span, int64_t cap, size_t row, Copy copy) {
    if (span.lo < 0 || span.hi <= span.lo || span.hi - span.lo > cap || !row) return false;
    const auto offset = span.lo % cap, n = span.hi - span.lo;
    const auto first = std::min(n, cap - offset);
    return copy(size_t(offset) * row, 0, size_t(first) * row) &&
           (n == first || copy(0, size_t(first) * row, size_t(n - first) * row));
}

// Serialised by the drafter's snapshot_mu_. One instance per model load.
// A RAM image owns its opaque identity. Copies of the identity never own payload bytes.
class DraftSnapshots {
public:
    using Clock = std::chrono::steady_clock;
    using Ticket = std::shared_ptr<const void>;
    struct Stats {
        uint64_t saves = 0, hits = 0, misses = 0, expired = 0, retired = 0, evicted = 0, skipped = 0;
    } stats;
    void configure(size_t bytes, int64_t seconds) {
        entries_.clear();
        used_ = 0;
        budget_ = seconds > 0 ? bytes : 0;
        ttl_ = std::chrono::seconds(std::max<int64_t>(0, seconds));
        stats = {};
    }
    size_t bytes() const { return used_; }
    bool enabled() const { return budget_ != 0; }

    template<class Read>
    bool save(Ticket& owner, DraftSpan span, size_t size, Read read, Clock::time_point now = Clock::now()) {
        owner.reset();
        prune(now);
        if (!enabled() || !size || size > budget_ || span.lo < 0 || span.hi <= span.lo) {
            ++stats.skipped;
            return true;
        }
        while (used_ > budget_ - size) {
            used_ -= entries_.back().size;
            entries_.pop_back();
            ++stats.evicted;
        }
        try {
            auto id = std::make_shared<unsigned char>(0);
            Entry item{id, span, now, size, std::make_unique_for_overwrite<uint8_t[]>(size)};
            if (!read(item.data.get())) { ++stats.skipped; return false; }
            entries_.push_front(std::move(item));
            owner = std::move(id);
            used_ += size;
            ++stats.saves;
        } catch (const std::bad_alloc&) {
            ++stats.skipped;
        }
        return true;
    }

    template<class Write>
    bool restore(const Ticket& owner, int64_t pos, DraftSpan& span, Write write,
                 Clock::time_point now = Clock::now()) {
        span = {pos, pos};
        prune(now);
        if (owner) for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->span.hi != pos || it->owner.lock() != owner) continue;
            if (!write(it->data.get(), it->size, it->span)) { ++stats.misses; return false; }
            span = it->span;
            it->used = now;
            entries_.splice(entries_.begin(), entries_, it);
            ++stats.hits;
            return true;
        }
        ++stats.misses;
        return true;
    }
private:
    struct Entry {
        std::weak_ptr<const void> owner;
        DraftSpan span;
        Clock::time_point used;
        size_t size;
        std::unique_ptr<uint8_t[]> data;
    };
    void prune(Clock::time_point now) {
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->owner.expired()) ++stats.retired;
            else if (now - it->used >= ttl_) ++stats.expired;
            else { ++it; continue; }
            used_ -= it->size;
            it = entries_.erase(it);
        }
    }
    size_t used_ = 0, budget_ = 0;
    std::chrono::seconds ttl_{0};
    std::list<Entry> entries_;
};
}  // namespace basalt::core
