/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::X64 {

using CodePtr = const void*;

/// Knows the emitted blocks and keeps the jumps between them up to date.
class BlockRegistry final {
public:
    struct Descriptor {
        CodePtr entrypoint;  // Entrypoint of emitted code
        size_t size;         // Length in bytes of emitted code
    };

    /// A 32-bit displacement in a block's code that leads to another block.
    struct Link {
        u32 displacement_offset;  // From the start of the code
        bool is_address;          // Of an instruction that takes the block's address; a jump otherwise
        u32 fallback_offset;      // Where a jump goes while the block is not there
        IR::LocationDescriptor target;
    };

    /// `unknown_block` is the address of a block that is not there.
    BlockRegistry(const u8* code, CodePtr unknown_block)
            : code(code), unknown_block(unknown_block) {}

    std::optional<Descriptor> Find(IR::LocationDescriptor location) const;
    void Add(IR::LocationDescriptor location, Descriptor block, std::span<const Link> links);
    void Remove(IR::LocationDescriptor location);
    void Clear();

    template<typename Function>
    void ForEach(Function&& function) const {
        for (const auto& [location, entry] : entries) {
            if (entry.entrypoint) {
                function(location, Descriptor{entry.entrypoint, entry.size});
            }
        }
    }

private:
    static constexpr u32 no_link = 0x7FFF'FFFF;
    struct LinkSite {
        u32 displacement_offset;
        u32 fallback_offset;
        u32 previous : 31;  // Of the same target
        u32 is_address : 1;
    };
    struct Entry {
        CodePtr entrypoint = nullptr;
        u32 size = 0;
        u32 last_link = no_link;
    };

    void SetLink(const LinkSite& site, CodePtr entrypoint) const;
    void SetLinks(const Entry& entry) const;

    const u8* code;
    CodePtr unknown_block;
    tsl::robin_map<IR::LocationDescriptor, Entry> entries;
    std::vector<LinkSite> sites;
};

}  // namespace Dynarmic::Backend::X64
