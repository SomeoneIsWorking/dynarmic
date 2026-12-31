/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/block_registry.h"

#include <atomic>

#include <mcl/assert.hpp>

namespace Dynarmic::Backend::X64 {

std::optional<BlockRegistry::Descriptor> BlockRegistry::Find(IR::LocationDescriptor location) const {
    const auto iter = entries.find(location);
    if (iter == entries.end() || !iter->second.entrypoint) {
        return std::nullopt;
    }
    return Descriptor{iter->second.entrypoint, iter->second.size};
}

void BlockRegistry::Add(IR::LocationDescriptor location, Descriptor block, std::span<const Link> links) {
    {
        Entry& entry = entries[location];
        entry.entrypoint = block.entrypoint;
        entry.size = static_cast<u32>(block.size);
    }
    ASSERT(sites.size() + links.size() < no_link);
    for (const Link& link : links) {
        Entry& target = entries[link.target];
        const LinkSite& site = sites.emplace_back(LinkSite{link.displacement_offset, link.fallback_offset, target.last_link, link.is_address});
        target.last_link = static_cast<u32>(sites.size() - 1);
        SetLink(site, target.entrypoint);
    }
    SetLinks(entries[location]);
}

void BlockRegistry::Remove(IR::LocationDescriptor location) {
    const auto iter = entries.find(location);
    if (iter == entries.end()) {
        return;
    }
    iter.value().entrypoint = nullptr;
    SetLinks(iter->second);
}

void BlockRegistry::Clear() {
    entries.clear();
    sites.clear();
}

void BlockRegistry::SetLinks(const Entry& entry) const {
    for (u32 index = entry.last_link; index != no_link; index = sites[index].previous) {
        SetLink(sites[index], entry.entrypoint);
    }
}

void BlockRegistry::SetLink(const LinkSite& site, CodePtr entrypoint) const {
    if (!entrypoint) {
        entrypoint = site.is_address ? unknown_block : code + site.fallback_offset;
    }
    u8* const displacement = const_cast<u8*>(code) + site.displacement_offset;
    const u8* const next_instruction = displacement + sizeof(s32);
    const s32 distance = static_cast<s32>(static_cast<const u8*>(entrypoint) - next_instruction);
    // Another thread may be running this code.
    std::atomic_ref{*reinterpret_cast<s32*>(displacement)}.store(distance, std::memory_order_release);
}

}  // namespace Dynarmic::Backend::X64
