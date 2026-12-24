/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <tuple>

namespace Dynarmic::Backend::X64 {

/// The routines that make a memory access through the user's callbacks, for each kind of access and pair of registers.
class FallbackTable final {
public:
    using Routine = void (*)();
    /// Whether it is ordered, its size in bits, and the registers of the address and the value.
    using Key = std::tuple<bool, std::size_t, int, int>;

    Routine& operator[](const Key& key) { return routines[Index(key)]; }

private:
    static constexpr std::size_t registers = 16;
    static constexpr std::size_t sizes = 5;

    static std::size_t Index(const Key& key) {
        const auto& [is_ordered, bitsize, address, value] = key;
        const std::size_t size = static_cast<std::size_t>(std::countr_zero(bitsize / 8));
        return ((is_ordered * sizes + size) * registers + static_cast<std::size_t>(address)) * registers + static_cast<std::size_t>(value);
    }

    std::array<Routine, 2 * sizes * registers * registers> routines{};
};

}  // namespace Dynarmic::Backend::X64
