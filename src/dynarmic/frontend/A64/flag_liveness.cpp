/* This file is part of the dynarmic project.
 * Copyright (c) 2025 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/frontend/A64/flag_liveness.h"

#include <boost/variant/get.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/a64_location_descriptor.h"

namespace Dynarmic::A64 {

namespace {

bool Matches(u32 instruction, u32 mask, u32 expected) {
    return (instruction & mask) == expected;
}

/// Without reading them.
bool SetsFlags(u32 instruction) {
    return Matches(instruction, 0x3F000000, 0x31000000)   // ADDS, SUBS (immediate)
        || Matches(instruction, 0x3F000000, 0x2B000000)   // ADDS, SUBS (register)
        || Matches(instruction, 0x7F000000, 0x6A000000)   // ANDS, BICS (register)
        || Matches(instruction, 0x7F800000, 0x72000000)   // ANDS (immediate)
        || Matches(instruction, 0xFF20FC07, 0x1E202000);  // FCMP, FCMPE
}

/// Whether it reads the flags, or goes where they may be read.
bool MayReadFlags(u32 instruction) {
    return Matches(instruction, 0xFF000000, 0x54000000)             // B.cond
        || Matches(instruction, 0x1FE00000, 0x1A000000)             // ADC, SBC, RMIF, SETF
        || Matches(instruction, 0x1FE00000, 0x1A400000)             // CCMP, CCMN
        || Matches(instruction, 0x1FE00000, 0x1A800000)             // CSEL and the like
        || Matches(instruction, 0xFF200400, 0x1E200400)             // FCCMP, FCSEL
        || Matches(instruction, 0xFE000000, 0xD6000000)             // BR, BLR, RET
        || Matches(instruction, 0xFF000000, 0xD4000000)             // SVC, BRK
        || Matches(instruction, 0xFFFF0000, 0x00000000)             // UDF
        || (Matches(instruction, 0xFF000000, 0xD5000000)            // System
            && !Matches(instruction, 0xFFFFF000, 0xD5032000)        // Hints
            && !Matches(instruction, 0xFFFFF000, 0xD5033000)        // Barriers
            && (!Matches(instruction, 0xFFF00000, 0xD5300000)       // MRS
                || Matches(instruction, 0xFFFFFFE0, 0xD53B4200)));  // NZCV
}

s64 SignedField(u32 instruction, unsigned lowest, unsigned width) {
    return static_cast<s64>(static_cast<u64>(instruction) << (64 - lowest - width)) >> (64 - width);
}

class Search {
public:
    explicit Search(const MemoryReadCodeFuncType& read_code)
            : read_code(read_code) {}

    bool IsOverwrittenFrom(u64 pc) {
        while (budget != 0) {
            --budget;
            const std::optional<u32> instruction = read_code(pc);
            if (!instruction || MayReadFlags(*instruction)) {
                return false;
            }
            if (SetsFlags(*instruction)) {
                return true;
            }
            if (Matches(*instruction, 0x7C000000, 0x14000000)) {  // B, BL
                pc += SignedField(*instruction, 0, 26) * 4;
                continue;
            }
            if (Matches(*instruction, 0x7E000000, 0x34000000)) {  // CBZ, CBNZ
                if (!IsOverwrittenFrom(pc + SignedField(*instruction, 5, 19) * 4)) {
                    return false;
                }
            } else if (Matches(*instruction, 0x7E000000, 0x36000000)) {  // TBZ, TBNZ
                if (!IsOverwrittenFrom(pc + SignedField(*instruction, 5, 14) * 4)) {
                    return false;
                }
            }
            pc += 4;
        }
        return false;
    }

    bool IsOverwrittenAfter(const IR::Terminal& terminal) {
        if (const auto* const branch = boost::get<IR::Term::If>(&terminal)) {
            return IsOverwrittenAfter(branch->then_) && IsOverwrittenAfter(branch->else_);
        }
        if (const auto* const branch = boost::get<IR::Term::CheckBit>(&terminal)) {
            return IsOverwrittenAfter(branch->then_) && IsOverwrittenAfter(branch->else_);
        }
        const auto* const link = boost::get<IR::Term::LinkBlock>(&terminal);
        return link && IsOverwrittenFrom(LocationDescriptor{link->next}.PC());
    }

private:
    const MemoryReadCodeFuncType& read_code;
    int budget = 48;
};

}  // namespace

bool AreFlagsOverwritten(const IR::Terminal& terminal, const MemoryReadCodeFuncType& read_code) {
    return Search{read_code}.IsOverwrittenAfter(terminal);
}

}  // namespace Dynarmic::A64
