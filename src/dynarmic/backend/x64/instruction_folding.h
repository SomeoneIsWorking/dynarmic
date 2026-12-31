/* This file is part of the dynarmic project.
 * Copyright (c) 2025 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <functional>
#include <vector>

#include <mcl/stdint.hpp>

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::X64 {

/// What an instruction does along with others that are gone from the block, or that it leaves to them.
struct InstructionFold {
    /// A plain load or store at the guest's address: one move, which leaves the processor's flags alone.
    bool is_direct_access = false;
    /// The processor's flags are all that is needed of it: they go straight to the instructions that ask for them.
    bool is_flags_only = false;
    /// Its value goes to a vector register of its own, the rest of which is zero.
    bool is_vector = false;
    /// An addition's second operand is shifted left by this.
    u8 index_shift = 0;
    /// Added to a direct access's address.
    s32 address_offset = 0;
};

/// The folds of one block, by the instructions' names.
class InstructionFolds {
public:
    const InstructionFold& Of(const IR::Inst* inst) const;

    struct Options {
        /// Whether a memory access is certain to be a plain one.
        std::function<bool(const IR::Inst&)> is_direct_access;
        /// Whether nothing changes the processor's flags between the last instruction and the terminal.
        bool terminal_follows;
        /// Whether whatever comes after the block sets the guest's flags before it reads them.
        bool flags_end_with_block;
    };
    /// Changes the block to match.
    static InstructionFolds Fold(IR::Block& block, const Options& options);

    /// Whether what is emitted for it leaves the processor's flags alone, but for those of a compare.
    bool LeavesFlags(const IR::Inst& inst) const;

private:
    InstructionFold* For(const IR::Inst* inst);
    bool FoldAddress(IR::Inst& access);
    bool FoldIndex(IR::Inst& addition);
    void FoldVector(const IR::Inst& extension);
    void FoldFlags(IR::Block& block, const Options& options);
    void FoldCheckBit(IR::Block& block);

    std::vector<InstructionFold> folds;
};

/// Whether an addition or subtraction is only an address computation to the processor.
bool IsAddressComputation(IR::Inst& inst);

}  // namespace Dynarmic::Backend::X64
