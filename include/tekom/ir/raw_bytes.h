#pragma once

/**
 * @brief Borrowed or owned raw bytes, shared by the parser IR graph, the model
 *        and the WeightDispatcher.
 *
 * Two backing modes:
 *  - owned (eager, default): bytes live in a std::vector — the representation
 *    used before the zero-copy path existed; kept byte-identical.
 *  - borrowed (zero-copy): bytes point into a live mmap (kept alive by `owner`).
 *    No physical copy is made at parse time — the OS serves the file pages on
 *    demand. Copying bytes out (e.g. to the device) is the caller's explicit
 *    decision and remains a full copy.
 */

#include <cstddef>
#include <cstring>
#include <memory>
#include <vector>

namespace tekom {

struct RawBytes {
    std::vector<uint8_t> owned;           // eager path (default)
    const uint8_t* borrowed = nullptr;    // zero-copy path
    size_t borrowed_size = 0;
    std::shared_ptr<void> owner;          // keeps the mmap alive (type-erased)

    RawBytes() = default;
    RawBytes(const RawBytes& o)
        : owned(o.owned), borrowed(o.borrowed), borrowed_size(o.borrowed_size), owner(o.owner) {}
    RawBytes(RawBytes&& o) noexcept
        : owned(std::move(o.owned)), borrowed(o.borrowed), borrowed_size(o.borrowed_size), owner(std::move(o.owner)) {
        o.borrowed = nullptr;
        o.borrowed_size = 0;
        o.owner.reset();
    }

    const uint8_t* data() const { return borrowed ? borrowed : owned.data(); }
    size_t size() const { return borrowed ? borrowed_size : owned.size(); }
    bool empty() const { return size() == 0; }

    bool operator==(const std::vector<uint8_t>& o) const {
        if (size() != o.size()) return false;
        if (size() == 0) return true;
        return std::memcmp(data(), o.data(), o.size()) == 0;
    }
    bool operator!=(const std::vector<uint8_t>& o) const { return !(*this == o); }

    bool operator==(const RawBytes& o) const {
        if (size() != o.size()) return false;
        if (size() == 0) return true;
        return std::memcmp(data(), o.data(), o.size()) == 0;
    }
    bool operator!=(const RawBytes& o) const { return !(*this == o); }

    // Deep copy from an owned vector (eager copy — deliberate, not zero-copy).
    RawBytes& operator=(const std::vector<uint8_t>& o) {
        owned = o;
        borrowed = nullptr;
        borrowed_size = 0;
        owner.reset();
        return *this;
    }
    RawBytes& operator=(std::vector<uint8_t>&& o) {
        owned = std::move(o);
        borrowed = nullptr;
        borrowed_size = 0;
        owner.reset();
        return *this;
    }
    // Copy-assign between RawBytes: borrowed mode shares the owner (cheap — no
    // bytes are copied); owned mode deep-copies.
    RawBytes& operator=(const RawBytes& o) {
        borrowed = o.borrowed;
        borrowed_size = o.borrowed_size;
        owner = o.owner;
        if (o.borrowed) {
            owned.clear();
        } else {
            owned = o.owned;
        }
        return *this;
    }
    RawBytes& operator=(RawBytes&& o) noexcept {
        borrowed = o.borrowed;
        borrowed_size = o.borrowed_size;
        owner = std::move(o.owner);
        owned = std::move(o.owned);
        o.borrowed = nullptr;
        o.borrowed_size = 0;
        o.owner.reset();
        return *this;
    }

    void clear() {
        owned.clear();
        borrowed = nullptr;
        borrowed_size = 0;
        owner.reset();
    }
};

}  // namespace tekom
