/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/translate/exclusive_analysis.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace Dynarmic::A64 {

namespace {

constexpr size_t max_instructions = 128;

/// A place on a path from the exclusive read.
struct Step {
    u64 pc;
    bool used_memory;

    bool operator==(const Step&) const = default;
};

constexpr bool Matches(u32 instruction, u32 mask, u32 expected) {
    return (instruction & mask) == expected;
}

constexpr bool IsExclusiveWrite(u32 instruction) {
    return Matches(instruction, 0x3FC00000, 0x08000000);
}

constexpr bool IsLoadOrStore(u32 instruction) {
    return Matches(instruction, 0x0A000000, 0x08000000);
}

constexpr u64 Target(u64 pc, u32 instruction, int low_bit, int bits) {
    const u64 field = (instruction >> low_bit) & ((u64{1} << bits) - 1);
    const u64 sign = u64{1} << (bits - 1);
    return pc + ((field ^ sign) - sign) * 4;
}

}  // anonymous namespace

bool IsExclusiveRead(u32 instruction) {
    return Matches(instruction, 0x3FC00000, 0x08400000);
}

bool IsExclusiveByValue(u64 pc, const MemoryReadCodeFuncType& memory_read_code) {
    std::vector<Step> steps{{pc + 4, false}};
    const auto add = [&steps](Step step) {
        if (std::find(steps.begin(), steps.end(), step) == steps.end()) {
            steps.push_back(step);
        }
    };

    for (size_t i = 0; i < steps.size(); ++i) {
        if (i == max_instructions) {
            return false;
        }
        const Step step = steps[i];
        const auto code = memory_read_code(step.pc);
        if (!code) {
            return false;
        }
        const u32 instruction = *code;

        if (IsExclusiveWrite(instruction)) {
            if (step.used_memory) {
                return false;
            }
        } else if (IsExclusiveRead(instruction) || Matches(instruction, 0xFFFFF0FF, 0xD503305F)) {
            // Another exclusive read or CLREX ends the reservation.
        } else if (Matches(instruction, 0xFC000000, 0x14000000)) {  // B
            add({Target(step.pc, instruction, 0, 26), step.used_memory});
        } else if (Matches(instruction, 0xFF000010, 0x54000000) || Matches(instruction, 0x7E000000, 0x34000000)) {  // B.cond, CBZ, CBNZ
            add({step.pc + 4, step.used_memory});
            add({Target(step.pc, instruction, 5, 19), step.used_memory});
        } else if (Matches(instruction, 0x7E000000, 0x36000000)) {  // TBZ, TBNZ
            add({step.pc + 4, step.used_memory});
            add({Target(step.pc, instruction, 5, 14), step.used_memory});
        } else if (Matches(instruction, 0xFC000000, 0x94000000) || Matches(instruction, 0xFE000000, 0xD6000000) || Matches(instruction, 0xFF000000, 0xD4000000)) {
            // Calls, returns and exceptions leave the function; reservations do not live across them.
        } else {
            add({step.pc + 4, step.used_memory || IsLoadOrStore(instruction)});
        }
    }
    return true;
}

}  // namespace Dynarmic::A64
