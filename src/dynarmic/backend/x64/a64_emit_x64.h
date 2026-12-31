/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <shared_mutex>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "dynarmic/backend/block_range_information.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/fallback_table.h"
#include "dynarmic/backend/x64/fastmem_patch.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/A64/config.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::Backend::X64 {

/// A processor's own table of the blocks that jumps to computed addresses reached last. Each place has a second one beside it.
/// Many places are in use at once, so a larger table costs more in cache misses than it saves in lookups.
struct FastDispatchTable {
    struct Entry {
        u64 location_descriptor = 0xFFFF'FFFF'FFFF'FFFFull;
        const void* code_ptr = nullptr;
    };
    static_assert(sizeof(Entry) == 0x10);
    static constexpr size_t size = 0x8000;
    static constexpr u64 mask = (size - 1) * sizeof(Entry);

    alignas(64) std::array<Entry, size> entries;
};

/// Whether r13 holds what is added to a guest address. Without it, a guest address is the address itself.
inline bool HasFastmemBase(const A64::UserConfig& conf) {
    return conf.fastmem_pointer && (*conf.fastmem_pointer != 0 || conf.fastmem_address_space_bits != 64);
}

struct A64EmitContext final : public EmitContext {
    A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block);

    A64::LocationDescriptor Location() const;
    bool IsSingleStep() const;
    FP::FPCR FPCR(bool fpcr_controlled = true) const override;

    bool HasOptimization(OptimizationFlag flag) const override {
        return conf.HasOptimization(flag);
    }

    const A64::UserConfig& conf;
};

/// What is known of all emitted blocks, whichever emitter they are from.
struct A64EmittedBlocks {
    /// Held to look anything up (shared) and to change it (alone).
    std::shared_mutex mutex;
    /// Goes up whenever blocks are forgotten: what a processor remembers of them is then out of date.
    std::atomic<u64> generation = 0;
    /// Of every block. Forgetting code and faults are rare, blocks are many, so these are filled in only then.
    BlockRangeInformation<u64> ranges;
    tsl::robin_map<u64, FastmemPatchInfo> fastmem_patches;
    struct NewRange {
        boost::icl::discrete_interval<u64> range;
        IR::LocationDescriptor location;
    };
    std::vector<NewRange> new_ranges;
    std::vector<std::pair<u64, FastmemPatchInfo>> new_fastmem_patches;
    void FileNew();
    std::set<DoNotFastmemMarker> do_not_fastmem;
    std::atomic<bool> has_do_not_fastmem = false;
};

/// Emits blocks. Several can work at once, each on its own thread and with its own cursor into the code.
class A64EmitX64 final : public EmitX64 {
public:
    /// Emits what all blocks need, which has to be done before any other emitter starts.
    A64EmitX64(BlockOfCode& code, const A64::UserConfig& conf);
    A64EmitX64(BlockOfCode& code, const A64EmitX64& primary);
    ~A64EmitX64() override;

    struct EmittedBlock {
        A64::LocationDescriptor location;
        A64::LocationDescriptor end_location;
        BlockDescriptor descriptor;
        /// Where its emitter was before it.
        BlockOfCode::Cursor begin;
    };

    /**
     * Emit host machine code for a basic block with intermediate representation `block`.
     * Nothing runs or knows it until `Publish`.
     * `flags_end_with_block`: whatever comes after it sets the guest's flags before it reads them.
     * @note block is modified.
     */
    EmittedBlock Emit(IR::Block& block, bool flags_end_with_block);
    /// Makes the block emitted last known. The next ones need `Blocks().mutex`.
    void Publish(const EmittedBlock& block);
    /// Gives up the block emitted last.
    void Discard(const EmittedBlock& block);

    void ClearCache() override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges);

    A64EmittedBlocks& Blocks() const { return *blocks; }
    const BlockRegistry& Registry() const { return *registry; }

protected:
    /// What all processors that run the code have in common; the rest is in A64JitState.
    const A64::UserConfig& conf;
    RegAlloc reg_alloc;
    /// Where the guest's code goes on after the block being emitted.
    u64 end_pc = 0;
    std::shared_ptr<A64EmittedBlocks> blocks;

    template<auto callback>
    StateCallback UserCallback() const {
        return StateCallback{Devirtualize<callback>(conf.callbacks), offsetof(A64JitState, callbacks) - A64JitState::PointerBias};
    }
    void EmitLoadUserConfig(Xbyak::Reg64 reg);
    void EmitLoadMonitorAddressPointer(Xbyak::Reg64 reg);
    void EmitLoadMonitorValuePointer(Xbyak::Reg64 reg);

    void (*memory_read_128)();
    void (*memory_write_128)();
    void (*memory_exclusive_write_128)();
    void GenMemory128Accessors();

    FallbackTable read_fallbacks;
    FallbackTable write_fallbacks;
    FallbackTable exclusive_write_fallbacks;
    void GenFastmemFallbacks();

    const void* terminal_handler_pop_rsb_hint;
    const void* terminal_handler_fast_dispatch_hint = nullptr;
    void GenTerminalHandlers();

    // Microinstruction emitters
    void EmitPushRSB(EmitContext& ctx, IR::Inst* inst);
#define OPCODE(...)
#define A32OPC(...)
#define A64OPC(name, type, ...) void EmitA64##name(A64EmitContext& ctx, IR::Inst* inst);
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

    // Helpers
    std::string LocationDescriptorToFriendlyName(const IR::LocationDescriptor&) const override;

    // Fastmem information
    std::vector<std::pair<u64, FastmemPatchInfo>> new_fastmem_patches;
    const tsl::robin_map<u64, FastmemPatchInfo>& FastmemPatches() const { return blocks->fastmem_patches; }
    void AddFastmemPatch(u64 rip, const FastmemPatchInfo& info) { new_fastmem_patches.emplace_back(rip, info); }
    bool IsKeptFromFastmem(const DoNotFastmemMarker& marker) const;
    void KeepFromFastmem(DoNotFastmemMarker marker);
    std::optional<DoNotFastmemMarker> ShouldFastmem(A64EmitContext& ctx, IR::Inst* inst) const;
    FakeCall FastmemCallback(u64 rip);

    // Memory access helpers
    void EmitCheckMemoryAbort(A64EmitContext& ctx, IR::Inst* inst, Xbyak::Label* end = nullptr);
    void EmitDirectAccessFallback(A64EmitContext& ctx, const void* access, Xbyak::Reg64 vaddr, s32 offset, void (*fallback)(), const DoNotFastmemMarker& marker);
    /// `value` holds what the fallback reads or writes, between `before` and `after`.
    void EmitVectorAccessFallback(A64EmitContext& ctx, const void* access, Xbyak::Reg64 vaddr, s32 offset, Xbyak::Reg64 value, void (*fallback)(), const DoNotFastmemMarker& marker, std::function<void()> before, std::function<void()> after);
    /// Direct accesses to a value in a vector register.
    template<std::size_t bitsize>
    void EmitVectorRead(A64EmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args);
    template<std::size_t bitsize>
    void EmitVectorWrite(A64EmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryRead(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitMemoryWrite(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemory(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveReadMemoryInline(A64EmitContext& ctx, IR::Inst* inst);
    template<std::size_t bitsize, auto callback>
    void EmitExclusiveWriteMemoryInline(A64EmitContext& ctx, IR::Inst* inst);

    // Terminal instruction emitters
    void EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::ReturnToDispatch terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::PopRSBHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::FastDispatchHint terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;
    void EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) override;

    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& locations);
    void EmitReturnToDispatchAt(const IR::LocationDescriptor& location);
    bool IsDirectAccess(const A64EmitContext& ctx, const IR::Inst& inst) const;
    /// A link that leads back to the dispatcher for as long as the target is not known.
    void EmitLinkOrReturn(const IR::LocationDescriptor& target, Link link, IR::Cond cond = IR::Cond::AL);
    /// The target of a terminal that is one jump whatever happens.
    std::optional<IR::LocationDescriptor> PlainJumpTarget(const IR::Terminal& terminal, bool is_single_step) const;
    void EmitBranches(IR::Cond cond, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step);
};

}  // namespace Dynarmic::Backend::X64
