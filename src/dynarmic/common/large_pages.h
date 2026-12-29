/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

#ifdef __linux__
#    include <sys/mman.h>
#endif

namespace Dynarmic {

/// Asks for large pages behind memory that nothing has touched yet, where the host has them for the asking.
/// Without them most of the lookups below miss the TLB as well as the cache.
inline void AskForLargePages([[maybe_unused]] void* memory, [[maybe_unused]] std::size_t size) {
#ifdef __linux__
    madvise(memory, size, MADV_HUGEPAGE);
#endif
}

}  // namespace Dynarmic
