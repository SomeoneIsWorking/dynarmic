/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <mcl/bitsizeof.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>
#include <xbyak/xbyak.h>
#include <xbyak/xbyak_util.h>

#include "dynarmic/backend/exception_handler.h"
#include "dynarmic/backend/x64/block_registry.h"
#include "dynarmic/backend/x64/instruction_folding.h"
#include "dynarmic/backend/x64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/location_descriptor.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic {
enum class OptimizationFlag : u32;
}  // namespace Dynarmic

namespace Dynarmic::Backend::X64 {

class BlockOfCode;

using A64FullVectorWidth = std::integral_constant<size_t, 128>;

// Array alias that always sizes itself according to the given type T
// relative to the size of a vector register. e.g. T = u32 would result
// in a std::array<u32, 4>.
template<typename T>
using VectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T>>;

template<typename T>
using HalfVectorArray = std::array<T, A64FullVectorWidth::value / mcl::bitsizeof<T> / 2>;

/// What the processor's flags hold between two instructions of a block.
class HostFlags {
public:
    /// They are those of `nzcv` now, with the guest's carry as it is.
    void SetTo(const IR::Inst* nzcv) {
        value = nzcv;
        is_guest = false;
        is_carry_inverted = false;
    }

    /// The guest's flags are nowhere else than here.
    void SetToOnly(const IR::Inst* nzcv, bool carry_inverted) {
        value = nzcv;
        is_guest = true;
        is_carry_inverted = carry_inverted;
        is_in_memory = false;
    }

    /// The guest's flags in memory were set from `nzcv`.
    void GuestSetTo(const IR::Inst* nzcv) {
        is_guest = value != nullptr && value == nzcv;
        is_in_memory = true;
    }

    /// Something changed them.
    void Forget() {
        value = nullptr;
        is_guest = false;
        result_of = nullptr;
    }

    /// The guest's flags were written to memory in some other way.
    void GuestIsInMemory() { is_in_memory = true; }

    void InvertCarry() { is_carry_inverted = !is_carry_inverted; }

    /// They tell of a result what `test` would.
    void SetToResultOf(const IR::Inst* inst) { result_of = inst; }

    bool HoldAny() const { return value != nullptr || result_of != nullptr; }
    bool Hold(const IR::Inst* nzcv) const { return value == nzcv; }
    bool HoldGuest() const { return is_guest; }
    bool HoldInvertedCarry() const { return is_carry_inverted; }
    bool HoldResultOf(const IR::Inst* inst) const { return result_of == inst; }
    bool AreGuestInMemory() const { return is_in_memory; }

    /// The check bit, as a condition of the flags, unless it is in memory.
    std::optional<IR::Cond> check_bit;

private:
    const IR::Inst* value = nullptr;
    const IR::Inst* result_of = nullptr;
    bool is_guest = false;
    bool is_carry_inverted = false;
    bool is_in_memory = true;
};

/// Has the processor's flags answer the guest's `cond`, and returns what to ask them. Changes rax, unless they hold the
/// guest's flags already.
IR::Cond LoadFlagsForCond(BlockOfCode& code, HostFlags& flags, IR::Cond cond);

struct EmitContext {
    EmitContext(RegAlloc& reg_alloc, IR::Block& block);
    virtual ~EmitContext();

    void EraseInstruction(IR::Inst* inst);

    virtual FP::FPCR FPCR(bool fpcr_controlled = true) const = 0;

    virtual bool HasOptimization(OptimizationFlag flag) const = 0;

    RegAlloc& reg_alloc;
    IR::Block& block;
    HostFlags flags;
    InstructionFolds folds;

    std::vector<std::function<void()>> deferred_emits;
};

using SharedLabel = std::shared_ptr<Xbyak::Label>;

inline SharedLabel GenSharedLabel() {
    return std::make_shared<Xbyak::Label>();
}

class EmitX64 {
public:
    using BlockDescriptor = BlockRegistry::Descriptor;

    explicit EmitX64(BlockOfCode& code);
    /// Emits into the same code as another, through a cursor of its own.
    EmitX64(BlockOfCode& code, const EmitX64& primary);
    virtual ~EmitX64();

    /// Looks up an emitted host block in the cache.
    std::optional<BlockDescriptor> GetBasicBlock(IR::LocationDescriptor descriptor) const;

    /// Empties the entire cache.
    virtual void ClearCache();

    /// Invalidates a selection of basic blocks.
    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& locations);

protected:
    // Microinstruction emitters
#define OPCODE(name, type, ...) void Emit##name(EmitContext& ctx, IR::Inst* inst);
#define A32OPC(...)
#define A64OPC(...)
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    virtual std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const = 0;
    void EmitAddCycles(size_t cycles);
    Xbyak::Label EmitCond(IR::Cond cond);
    /// Jumps where the processor's flags say so.
    void EmitJump(IR::Cond cond, Xbyak::Label& target);
    BlockDescriptor RegisterBlock(const IR::LocationDescriptor& location_descriptor, CodePtr entrypoint, size_t size);
    void PushRSBHelper(Xbyak::Reg64 loc_desc_reg, Xbyak::Reg64 index_reg, IR::LocationDescriptor target);

    void EmitVerboseDebuggingOutput(RegAlloc& reg_alloc);

    // Terminal instruction emitters
    void EmitTerminal(IR::Terminal terminal, IR::LocationDescriptor initial_location, bool is_single_step);
    virtual void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;
    virtual void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) = 0;

    // Links between blocks
    enum class Link {
        Jmp,
        Jz,
        Jg,
        /// Jumps where the processor's flags say so.
        Conditional,
        /// Puts the target's address into rcx.
        Rcx,
    };
    /// Emits a jump that goes on to the next instruction for as long as the target is not known.
    void EmitLink(const IR::LocationDescriptor& target, Link link, IR::Cond cond = IR::Cond::AL);

    // State
    BlockOfCode& code;
    ExceptionHandler exception_handler;
    bool supports_fastmem;
    std::shared_ptr<BlockRegistry> registry;
    /// What the processor's flags hold where the block's terminal begins.
    HostFlags terminal_flags;
    /// Links of the block being emitted.
    std::vector<BlockRegistry::Link> new_links;
};

}  // namespace Dynarmic::Backend::X64
