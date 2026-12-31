/* This file is part of the dynarmic project.
 * Copyright (c) 2025 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/instruction_folding.h"

#include <algorithm>
#include <limits>

#include <boost/variant/get.hpp>

#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

namespace {

bool FitsInS32(s64 value) {
    return value >= std::numeric_limits<s32>::min() && value <= std::numeric_limits<s32>::max();
}

bool IsImmediateBit(const IR::Value& value, bool bit) {
    return value.IsImmediate() && value.GetU1() == bit;
}

/// Whether it sets the processor's flags to the guest's by itself; after others, they are taken from the result.
bool SetsGuestFlags(IR::Opcode opcode) {
    return opcode == IR::Opcode::Add32 || opcode == IR::Opcode::Add64 || opcode == IR::Opcode::Sub32 || opcode == IR::Opcode::Sub64;
}

bool ReadsGuestFlags(const IR::Terminal& terminal) {
    if (const auto* const check_bit = boost::get<IR::Term::CheckBit>(&terminal)) {
        return ReadsGuestFlags(check_bit->then_) || ReadsGuestFlags(check_bit->else_);
    }
    if (const auto* const check_halt = boost::get<IR::Term::CheckHalt>(&terminal)) {
        return ReadsGuestFlags(check_halt->else_);
    }
    return boost::get<IR::Term::If>(&terminal) != nullptr;
}

}  // namespace

bool IsAddressComputation(IR::Inst& inst) {
    const bool is_subtraction = inst.GetOpcode() == IR::Opcode::Sub32 || inst.GetOpcode() == IR::Opcode::Sub64;
    if (inst.HasAssociatedPseudoOperation() || !IsImmediateBit(inst.GetArg(2), is_subtraction)) {
        return false;
    }
    if (!is_subtraction) {
        return true;
    }
    const IR::Value subtrahend = inst.GetArg(1);
    if (!subtrahend.IsImmediate()) {
        return false;
    }
    const s64 value = static_cast<s64>(subtrahend.GetImmediateAsU64());
    return FitsInS32(value) && value != std::numeric_limits<s32>::min();
}

const InstructionFold& InstructionFolds::Of(const IR::Inst* inst) const {
    static constexpr InstructionFold none;
    const size_t name = inst->GetName();
    return name < folds.size() ? folds[name] : none;
}

InstructionFold* InstructionFolds::For(const IR::Inst* inst) {
    // Instructions without a name share 0.
    return inst->GetName() != 0 ? &folds[inst->GetName()] : nullptr;
}

bool InstructionFolds::LeavesFlags(const IR::Inst& inst) const {
    switch (inst.GetOpcode()) {
    case IR::Opcode::Void:
    case IR::Opcode::Identity:
    case IR::Opcode::GetCarryFromOp:
    case IR::Opcode::GetOverflowFromOp:
    case IR::Opcode::GetNZCVFromOp:
    case IR::Opcode::A64SetNZCV:
    case IR::Opcode::A64GetW:
    case IR::Opcode::A64GetX:
    case IR::Opcode::A64GetS:
    case IR::Opcode::A64GetD:
    case IR::Opcode::A64GetQ:
    case IR::Opcode::A64GetSP:
    case IR::Opcode::A64SetW:
    case IR::Opcode::A64SetX:
    case IR::Opcode::A64SetS:
    case IR::Opcode::A64SetD:
    case IR::Opcode::A64SetQ:
    case IR::Opcode::A64SetSP:
    case IR::Opcode::LeastSignificantWord:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::SignExtendByteToLong:
    case IR::Opcode::SignExtendHalfToLong:
    case IR::Opcode::SignExtendWordToLong:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
    case IR::Opcode::ZeroExtendWordToLong:
    case IR::Opcode::ZeroExtendLongToQuad:
    case IR::Opcode::VectorGetElement32:
    case IR::Opcode::VectorGetElement64:
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
        return true;
    case IR::Opcode::Add32:
    case IR::Opcode::Add64:
    case IR::Opcode::Sub32:
    case IR::Opcode::Sub64:
        return IsAddressComputation(const_cast<IR::Inst&>(inst));
    default:
        return Of(&inst).is_direct_access;
    }
}

InstructionFolds InstructionFolds::Fold(IR::Block& block, const Options& options) {
    InstructionFolds result;
    size_t names = 0;
    for (const IR::Inst& inst : block) {
        names = std::max<size_t>(names, inst.GetName() + 1);
    }
    result.folds.resize(names);

    bool has_changed = false;
    for (IR::Inst& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::Add32 || inst.GetOpcode() == IR::Opcode::Add64) {
            has_changed |= result.FoldIndex(inst);
        } else if (inst.GetName() != 0 && options.is_direct_access(inst)) {
            result.For(&inst)->is_direct_access = true;
            has_changed |= result.FoldAddress(inst);
        }
    }
    if (has_changed) {
        Optimization::DeadCodeElimination(block);
    }
    for (const IR::Inst& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::ZeroExtendLongToQuad) {
            result.FoldVector(inst);
        }
    }
    result.FoldFlags(block, options);
    if (options.terminal_follows) {
        result.FoldCheckBit(block);
    }
    return result;
}

bool InstructionFolds::FoldAddress(IR::Inst& access) {
    s64 offset = 0;
    bool has_changed = false;
    for (;;) {
        const IR::Value address = access.GetArg(1);
        if (address.IsImmediate()) {
            break;
        }
        const IR::Inst* const sum = address.GetInst();
        const bool is_addition = sum->GetOpcode() == IR::Opcode::Add64 && IsImmediateBit(sum->GetArg(2), false);
        const bool is_subtraction = sum->GetOpcode() == IR::Opcode::Sub64 && IsImmediateBit(sum->GetArg(2), true);
        if ((!is_addition && !is_subtraction) || sum->GetArg(0).IsImmediate() || !sum->GetArg(1).IsImmediate()) {
            break;
        }
        const s64 change = static_cast<s64>(sum->GetArg(1).GetImmediateAsU64());
        if (!FitsInS32(change) || !FitsInS32(is_addition ? offset + change : offset - change)) {
            break;
        }
        offset = is_addition ? offset + change : offset - change;
        access.SetArg(1, sum->GetArg(0));
        has_changed = true;
    }
    For(&access)->address_offset = static_cast<s32>(offset);
    return has_changed;
}

bool InstructionFolds::FoldIndex(IR::Inst& addition) {
    const IR::Value index = addition.GetArg(1);
    if (index.IsImmediate() || !For(&addition) || !IsAddressComputation(addition)) {
        return false;
    }
    IR::Inst* const shift = index.GetInst();
    const IR::Opcode shift_opcode = addition.GetOpcode() == IR::Opcode::Add32 ? IR::Opcode::LogicalShiftLeft32 : IR::Opcode::LogicalShiftLeft64;
    if (shift->GetOpcode() != shift_opcode || shift->UseCount() != 1 || shift->GetArg(0).IsImmediate() || !shift->GetArg(1).IsImmediate()) {
        return false;
    }
    const u8 amount = shift->GetArg(1).GetU8();
    if (amount < 1 || amount > 3) {
        return false;
    }
    For(&addition)->index_shift = amount;
    addition.SetArg(1, shift->GetArg(0));
    return true;
}

void InstructionFolds::FoldVector(const IR::Inst& extension) {
    const auto source_of = [this](const IR::Inst& inst) -> IR::Inst* {
        const IR::Value value = inst.GetArg(0);
        return !value.IsImmediate() && value.GetInst()->UseCount() == 1 && For(value.GetInst()) ? value.GetInst() : nullptr;
    };
    IR::Inst* source = source_of(extension);
    IR::Opcode read = IR::Opcode::A64ReadMemory64;
    if (source && source->GetOpcode() == IR::Opcode::ZeroExtendWordToLong) {
        For(source)->is_vector = true;
        source = source_of(*source);
        read = IR::Opcode::A64ReadMemory32;
    }
    if (source && source->GetOpcode() == read && Of(source).is_direct_access) {
        For(source)->is_vector = true;
    }
}

void InstructionFolds::FoldFlags(IR::Block& block, const Options& options) {
    const IR::Terminal terminal = block.GetTerminal();
    const auto* const branch = boost::get<IR::Term::If>(&terminal);
    // The first condition is asked of the processor's flags, any other needs the guest's in memory.
    const bool terminal_needs_memory = branch ? !options.terminal_follows || ReadsGuestFlags(branch->then_) || ReadsGuestFlags(branch->else_) : ReadsGuestFlags(terminal);

    for (auto set = block.begin(); set != block.end(); ++set) {
        if (set->GetOpcode() != IR::Opcode::A64SetNZCV || set->GetArg(0).IsImmediate()) {
            continue;
        }
        IR::Inst* const flags = set->GetArg(0).GetInst();
        if (flags->GetOpcode() != IR::Opcode::GetNZCVFromOp || flags->UseCount() != 1 || !For(flags) || flags->GetArg(0).IsImmediate()) {
            continue;
        }
        IR::Inst* const operation = flags->GetArg(0).GetInst();
        const IR::Inst* const defined_by = SetsGuestFlags(operation->GetOpcode()) ? operation : flags;

        bool are_kept = true;
        for (auto inst = set; &*--inst != defined_by;) {
            are_kept &= LeavesFlags(*inst);
        }

        bool is_needed_in_memory = !are_kept;
        auto next = std::next(set);
        for (; next != block.end(); ++next) {
            are_kept &= LeavesFlags(*next);
            if (next->ReadsFromCPSR()) {
                is_needed_in_memory |= !are_kept;
            }
            if (next->WritesToCPSR()) {
                break;
            }
        }
        if (next == block.end()) {
            is_needed_in_memory |= !options.flags_end_with_block || terminal_needs_memory || (branch && !are_kept);
        }
        if (is_needed_in_memory) {
            continue;
        }
        For(flags)->is_flags_only = true;
        set->Invalidate();
    }
}

void InstructionFolds::FoldCheckBit(IR::Block& block) {
    if (block.empty() || block.back().GetOpcode() != IR::Opcode::A64SetCheckBit) {
        return;
    }
    const IR::Value bit = block.back().GetArg(0);
    if (bit.IsImmediate()) {
        return;
    }
    IR::Inst* const test = bit.GetInst();
    const bool is_test = test->GetOpcode() == IR::Opcode::IsZero32 || test->GetOpcode() == IR::Opcode::IsZero64 || test->GetOpcode() == IR::Opcode::TestBit;
    if (!is_test || test->UseCount() != 1 || !For(test)) {
        return;
    }
    for (auto inst = std::prev(block.end()); &*--inst != test;) {
        if (!LeavesFlags(*inst)) {
            return;
        }
    }
    For(test)->is_flags_only = true;
    block.back().Invalidate();
}

}  // namespace Dynarmic::Backend::X64
