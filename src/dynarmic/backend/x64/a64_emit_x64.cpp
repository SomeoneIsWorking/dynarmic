/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/x64/a64_emit_x64.h"

#include <fmt/format.h>
#include <fmt/ostream.h>
#include <mcl/assert.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/integer_of_size.hpp>

#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/abi.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/emit_x64.h"
#include "dynarmic/backend/x64/nzcv_util.h"
#include "dynarmic/backend/x64/perf_map.h"
#include "dynarmic/backend/x64/stack_layout.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

// TODO: Have ARM flags in host flags and not have them use up GPR registers unless necessary.
// TODO: Actually implement that proper instruction selector you've always wanted to sweetheart.

namespace Dynarmic::Backend::X64 {

using namespace Xbyak::util;

A64EmitContext::A64EmitContext(const A64::UserConfig& conf, RegAlloc& reg_alloc, IR::Block& block)
        : EmitContext(reg_alloc, block), conf(conf) {}

A64::LocationDescriptor A64EmitContext::Location() const {
    return A64::LocationDescriptor{block.Location()};
}

bool A64EmitContext::IsSingleStep() const {
    return Location().SingleStepping();
}

FP::FPCR A64EmitContext::FPCR(bool fpcr_controlled) const {
    return fpcr_controlled ? Location().FPCR() : Location().FPCR().ASIMDStandardValue();
}

static std::vector<HostLoc> GprOrder(const A64::UserConfig& conf) {
    std::vector<HostLoc> gprs{any_gpr};
    if (conf.page_table) {
        std::erase(gprs, HostLoc::R14);
    }
    if (HasFastmemBase(conf)) {
        std::erase(gprs, HostLoc::R13);
    }
    return gprs;
}

A64EmitX64::A64EmitX64(BlockOfCode& code, const A64::UserConfig& conf)
        : EmitX64(code), conf(conf), reg_alloc(code, GprOrder(conf), any_xmm), blocks(std::make_shared<A64EmittedBlocks>()) {
    GenMemory128Accessors();
    GenFastmemFallbacks();
    GenTerminalHandlers();
    code.PreludeComplete();

    exception_handler.SetFastmemCallback([this](u64 rip_) {
        const std::lock_guard lock{blocks->mutex};
        blocks->FileNew();
        return FastmemCallback(rip_);
    });
}

A64EmitX64::A64EmitX64(BlockOfCode& code, const A64EmitX64& primary)
        : EmitX64(code, primary)
        , conf(primary.conf)
        , reg_alloc(code, GprOrder(conf), any_xmm)
        , blocks(primary.blocks)
        , memory_read_128(primary.memory_read_128)
        , memory_write_128(primary.memory_write_128)
        , memory_exclusive_write_128(primary.memory_exclusive_write_128)
        , read_fallbacks(primary.read_fallbacks)
        , write_fallbacks(primary.write_fallbacks)
        , exclusive_write_fallbacks(primary.exclusive_write_fallbacks)
        , terminal_handler_pop_rsb_hint(primary.terminal_handler_pop_rsb_hint)
        , terminal_handler_fast_dispatch_hint(primary.terminal_handler_fast_dispatch_hint) {}

A64EmitX64::~A64EmitX64() = default;

void A64EmitX64::EmitLoadUserConfig(Xbyak::Reg64 reg) {
    code.mov(reg, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, conf)]);
}

void A64EmitX64::EmitLoadMonitorAddressPointer(Xbyak::Reg64 reg) {
    code.mov(reg, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, monitor_address)]);
}

void A64EmitX64::EmitLoadMonitorValuePointer(Xbyak::Reg64 reg) {
    code.mov(reg, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, monitor_value)]);
}

/// Conditions lie in pairs.
static IR::Cond Opposite(IR::Cond cond) {
    return static_cast<IR::Cond>(static_cast<size_t>(cond) ^ 1);
}

A64EmitX64::EmittedBlock A64EmitX64::Emit(IR::Block& block, bool flags_end_with_block) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }

    code.EnableWriting();
    SCOPE_EXIT {
        code.DisableWriting();
    };

    A64EmitContext ctx{conf, reg_alloc, block};

    ctx.folds = InstructionFolds::Fold(block, {
                                                  .is_direct_access = [&](const IR::Inst& inst) { return IsDirectAccess(ctx, inst); },
                                                  .terminal_follows = !conf.enable_cycle_counting,
                                                  .flags_end_with_block = flags_end_with_block,
                                              });

    // Start emitting.
    const BlockOfCode::Cursor begin = code.GetCursor();
    code.align();
    const u8* const entrypoint = code.getCurr();

    ASSERT(block.GetCondition() == IR::Cond::AL);

    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;
        if (!ctx.folds.LeavesFlags(*inst)) {
            ctx.flags.Forget();
        }
        ctx.reg_alloc.KeepFlags(ctx.flags.HoldAny());

        // Call the relevant Emit* member function.
        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)            \
    case IR::Opcode::name:                 \
        A64EmitX64::Emit##name(ctx, inst); \
        break;
#define A32OPC(...)
#define A64OPC(name, type, ...)               \
    case IR::Opcode::A64##name:               \
        A64EmitX64::EmitA64##name(ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC

        default:
            ASSERT_MSG(false, "Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        ctx.reg_alloc.EndOfInstruction();
        if (inst->GetOpcode() == IR::Opcode::And32 || inst->GetOpcode() == IR::Opcode::And64) {
            ctx.flags.SetToResultOf(inst);
        } else if (inst->WritesToCPSR()) {
            ctx.flags.GuestIsInMemory();
        }

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(reg_alloc);
        }
    }

    reg_alloc.AssertNoMoreUses();

    if (conf.enable_cycle_counting) {
        EmitAddCycles(block.CycleCount());
        ctx.flags.Forget();
    }
    ctx.reg_alloc.KeepFlags(false);
    terminal_flags = ctx.flags;
    end_pc = A64::LocationDescriptor{block.EndLocation()}.PC();
    EmitX64::EmitTerminal(block.GetTerminal(), ctx.Location().SetSingleStepping(false), ctx.IsSingleStep());
    code.int3();
    const size_t size = static_cast<size_t>(code.getCurr() - entrypoint);

    code.EnterCold();
    for (auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    code.LeaveCold();

    return {A64::LocationDescriptor{block.Location()}, A64::LocationDescriptor{block.EndLocation()}, {entrypoint, size}, begin};
}

void A64EmitX64::Publish(const EmittedBlock& block) {
    blocks->new_fastmem_patches.insert(blocks->new_fastmem_patches.end(), new_fastmem_patches.begin(), new_fastmem_patches.end());
    new_fastmem_patches.clear();
    blocks->new_ranges.push_back({boost::icl::discrete_interval<u64>::closed(block.location.PC(), block.end_location.PC() - 1), block.location});
    RegisterBlock(block.location, block.descriptor.entrypoint, block.descriptor.size);
}

void A64EmittedBlocks::FileNew() {
    for (const auto& [range, location] : new_ranges) {
        ranges.AddRange(range, location);
    }
    new_ranges.clear();
    for (const auto& [rip, info] : new_fastmem_patches) {
        fastmem_patches.insert_or_assign(rip, info);
    }
    new_fastmem_patches.clear();
}

void A64EmitX64::Discard(const EmittedBlock& block) {
    new_fastmem_patches.clear();
    new_links.clear();
    code.SetCursor(block.begin);
}

void A64EmitX64::ClearCache() {
    ++blocks->generation;
    EmitX64::ClearCache();
    blocks->ranges.ClearCache();
    blocks->fastmem_patches.clear();
    blocks->new_ranges.clear();
    blocks->new_fastmem_patches.clear();
}

void A64EmitX64::InvalidateCacheRanges(const boost::icl::interval_set<u64>& ranges) {
    blocks->FileNew();
    InvalidateBasicBlocks(blocks->ranges.InvalidateRanges(ranges));
}

void A64EmitX64::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& locations) {
    ++blocks->generation;
    EmitX64::InvalidateBasicBlocks(locations);
}

bool A64EmitX64::IsKeptFromFastmem(const DoNotFastmemMarker& marker) const {
    if (!blocks->has_do_not_fastmem) {
        return false;
    }
    const std::shared_lock lock{blocks->mutex};
    return blocks->do_not_fastmem.contains(marker);
}

void A64EmitX64::KeepFromFastmem(DoNotFastmemMarker marker) {
    blocks->do_not_fastmem.insert(marker);
    blocks->has_do_not_fastmem = true;
    InvalidateBasicBlocks({std::get<0>(marker)});
}

void A64EmitX64::GenTerminalHandlers() {
    // Ends up in rbx.
    const auto calculate_location_descriptor = [this] {
        // This calculation has to match up with A64::LocationDescriptor::UniqueHash
        static_assert(A64::LocationDescriptor::pc_mask == ~u64(0) >> 8);
        code.mov(rbx, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, pc)]);
        code.shl(rbx, 8);
        code.shr(rbx, 8);
        code.or_(rbx, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, fpcr_hash)]);
    };

    Xbyak::Label not_in_first, not_in_second, rsb_cache_miss;

    code.align();
    terminal_handler_pop_rsb_hint = code.getCurr<const void*>();
    calculate_location_descriptor();
    code.mov(eax, dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, rsb_ptr)]);
    code.sub(eax, 1);
    code.and_(eax, u32(A64JitState::RSBPtrMask));
    code.mov(dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, rsb_ptr)], eax);
    code.cmp(rbx, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, rsb_location_descriptors) + rax * sizeof(u64)]);
    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.jne(rsb_cache_miss);
    } else {
        code.jne(code.GetReturnFromRunCodeAddress());
    }
    code.jmp(qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, rsb_codeptrs) + rax * sizeof(u64)]);
    PerfMapRegister(terminal_handler_pop_rsb_hint, code.getCurr(), "a64_terminal_handler_pop_rsb_hint");

    if (conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        code.align();
        terminal_handler_fast_dispatch_hint = code.getCurr<const void*>();
        calculate_location_descriptor();
        code.L(rsb_cache_miss);
        using Entry = FastDispatchTable::Entry;
        const auto entry = xword[rbp];
        const auto location_descriptor = qword[rbp + offsetof(Entry, location_descriptor)];
        const auto code_ptr = qword[rbp + offsetof(Entry, code_ptr)];

        if (code.HasHostFeature(HostFeature::SSE42)) {
            code.xor_(ebp, ebp);
            code.crc32(ebp, ebx);
        } else {
            code.mov(ebp, ebx);
        }
        code.and_(ebp, FastDispatchTable::mask);
        code.add(rbp, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, fast_dispatch_table)]);
        code.cmp(rbx, location_descriptor);
        code.jne(not_in_first);
        code.jmp(code_ptr);
        code.L(not_in_first);
        code.xor_(rbp, sizeof(Entry));
        code.cmp(rbx, location_descriptor);
        code.jne(not_in_second);
        code.jmp(code_ptr);

        // What was in the first place moves to the second.
        code.L(not_in_second);
        code.xor_(rbp, sizeof(Entry));
        code.movaps(xmm0, entry);
        code.xor_(rbp, sizeof(Entry));
        code.movaps(entry, xmm0);
        code.xor_(rbp, sizeof(Entry));
        code.mov(location_descriptor, rbx);
        code.LookupBlock();
        code.mov(code_ptr, rax);
        code.jmp(rax);
        PerfMapRegister(terminal_handler_fast_dispatch_hint, code.getCurr(), "a64_terminal_handler_fast_dispatch_hint");
    }
}

void A64EmitX64::EmitPushRSB(EmitContext& ctx, IR::Inst* inst) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
        return;
    }

    EmitX64::EmitPushRSB(ctx, inst);
}

void A64EmitX64::EmitA64SetCheckBit(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg8 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt8();
    code.mov(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], to_store);
}

void A64EmitX64::EmitA64GetCFlag(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, cpsr_nzcv)]);
    code.shr(result, NZCV::x64_c_flag_bit);
    code.and_(result, 1);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.ScratchGpr().cvt32();

    code.mov(nzcv_raw, dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, cpsr_nzcv)]);

    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pext(nzcv_raw, nzcv_raw, tmp);
        code.shl(nzcv_raw, 28);
    } else {
        code.and_(nzcv_raw, NZCV::x64_mask);
        code.imul(nzcv_raw, nzcv_raw, NZCV::from_x64_multiplier);
        code.and_(nzcv_raw, NZCV::arm_mask);
    }

    ctx.reg_alloc.DefineValue(inst, nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCVRaw(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 nzcv_raw = ctx.reg_alloc.UseScratchGpr(args[0]).cvt32();

    code.shr(nzcv_raw, 28);
    if (code.HasHostFeature(HostFeature::FastBMI2)) {
        const Xbyak::Reg32 tmp = ctx.reg_alloc.ScratchGpr().cvt32();
        code.mov(tmp, NZCV::x64_mask);
        code.pdep(nzcv_raw, nzcv_raw, tmp);
    } else {
        code.imul(nzcv_raw, nzcv_raw, NZCV::to_x64_multiplier);
        code.and_(nzcv_raw, NZCV::x64_mask);
    }
    code.mov(dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, cpsr_nzcv)], nzcv_raw);
}

void A64EmitX64::EmitA64SetNZCV(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg32 to_store = ctx.reg_alloc.UseGpr(args[0]).cvt32();
    code.mov(dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, cpsr_nzcv)], to_store);
    ctx.flags.GuestSetTo(inst->GetArg(0).IsImmediate() ? nullptr : inst->GetArg(0).GetInst());
}

void A64EmitX64::EmitA64GetW(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();

    code.mov(result, dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetX(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();

    code.mov(result, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetS(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movd(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetD(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movq(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetQ(A64EmitContext& ctx, IR::Inst* inst) {
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    code.movaps(result, addr);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetSP(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    code.mov(result, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, sp)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, fpcr)]);
    ctx.reg_alloc.DefineValue(inst, result);
}

static u32 GetFPSRImpl(A64JitState* jit_state) {
    return jit_state->GetFpsr();
}

void A64EmitX64::EmitA64GetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(inst);
    code.lea(code.ABI_PARAM1, ptr[code.r15 - A64JitState::PointerBias]);
    code.stmxcsr(code.dword[code.r15 - A64JitState::PointerBias + offsetof(A64JitState, guest_MXCSR)]);
    code.CallFunction(GetFPSRImpl);
}

void A64EmitX64::EmitA64SetW(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else {
        // TODO: xmm variant
        const bool is_extended = ctx.reg_alloc.IsZeroExtendedInGpr(args[1]);
        const Xbyak::Reg64 to_store = is_extended ? ctx.reg_alloc.UseGpr(args[1]) : ctx.reg_alloc.UseScratchGpr(args[1]);
        if (!is_extended) {
            code.mov(to_store.cvt32(), to_store.cvt32());
        }
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetX(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Reg reg = inst->GetArg(0).GetA64RegRef();
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, reg) + sizeof(u64) * static_cast<size_t>(reg)];
    if (args[1].FitsInImmediateS32()) {
        code.mov(addr, args[1].GetImmediateS32());
    } else if (args[1].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[1]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64SetS(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    const Xbyak::Xmm tmp = ctx.reg_alloc.ScratchXmm();
    // TODO: Optimize
    code.pxor(tmp, tmp);
    code.movss(tmp, to_store);
    code.movaps(addr, tmp);
}

void A64EmitX64::EmitA64SetD(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseScratchXmm(args[1]);
    code.movq(to_store, to_store);  // TODO: Remove when able
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetQ(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const A64::Vec vec = inst->GetArg(0).GetA64VecRef();
    const auto addr = xword[r15 - A64JitState::PointerBias + offsetof(A64JitState, vec) + sizeof(u64) * 2 * static_cast<size_t>(vec)];

    const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[1]);
    code.movaps(addr, to_store);
}

void A64EmitX64::EmitA64SetSP(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, sp)];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

static void SetFPCRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpcr(value);
}

void A64EmitX64::EmitA64SetFPCR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, ptr[code.r15 - A64JitState::PointerBias]);
    code.CallFunction(SetFPCRImpl);
    code.ldmxcsr(code.dword[code.r15 - A64JitState::PointerBias + offsetof(A64JitState, guest_MXCSR)]);
}

static void SetFPSRImpl(A64JitState* jit_state, u32 value) {
    jit_state->SetFpsr(value);
}

void A64EmitX64::EmitA64SetFPSR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, {}, args[0]);
    code.lea(code.ABI_PARAM1, ptr[code.r15 - A64JitState::PointerBias]);
    code.CallFunction(SetFPSRImpl);
    code.ldmxcsr(code.dword[code.r15 - A64JitState::PointerBias + offsetof(A64JitState, guest_MXCSR)]);
}

void A64EmitX64::EmitA64SetPC(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const auto addr = qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, pc)];
    if (args[0].FitsInImmediateS32()) {
        code.mov(addr, args[0].GetImmediateS32());
    } else if (args[0].IsInXmm()) {
        const Xbyak::Xmm to_store = ctx.reg_alloc.UseXmm(args[0]);
        code.movq(addr, to_store);
    } else {
        const Xbyak::Reg64 to_store = ctx.reg_alloc.UseGpr(args[0]);
        code.mov(addr, to_store);
    }
}

void A64EmitX64::EmitA64CallSupervisor(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const u32 imm = args[0].GetImmediateU32();
    UserCallback<&A64::UserCallbacks::CallSVC>().EmitCall(code, [&](RegList param) {
        code.mov(param[0], imm);
    });
    // The kernel would have to execute ERET to get here, which would clear exclusive state.
    code.mov(code.byte[r15 - A64JitState::PointerBias + offsetof(A64JitState, exclusive_state)], u8(0));
}

void A64EmitX64::EmitA64ExceptionRaised(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate() && args[1].IsImmediate());
    const u64 pc = args[0].GetImmediateU64();
    const u64 exception = args[1].GetImmediateU64();
    UserCallback<&A64::UserCallbacks::ExceptionRaised>().EmitCall(code, [&](RegList param) {
        code.mov(param[0], pc);
        code.mov(param[1], exception);
    });
}

void A64EmitX64::EmitA64DataCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
    UserCallback<&A64::UserCallbacks::DataCacheOperationRaised>().EmitCall(code);
}

void A64EmitX64::EmitA64InstructionCacheOperationRaised(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.HostCall(nullptr, {}, args[0], args[1]);
    UserCallback<&A64::UserCallbacks::InstructionCacheOperationRaised>().EmitCall(code);
}

void A64EmitX64::EmitA64DataSynchronizationBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
    code.lfence();
}

void A64EmitX64::EmitA64DataMemoryBarrier(A64EmitContext&, IR::Inst*) {
    code.mfence();
}

void A64EmitX64::EmitA64InstructionSynchronizationBarrier(A64EmitContext& ctx, IR::Inst*) {
    if (!conf.hook_isb) {
        return;
    }

    ctx.reg_alloc.HostCall(nullptr);
    UserCallback<&A64::UserCallbacks::InstructionSynchronizationBarrierRaised>().EmitCall(code);
}

void A64EmitX64::EmitA64GetCNTFRQ(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.cntfrq_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetCNTPCT(A64EmitContext& ctx, IR::Inst* inst) {
    ctx.reg_alloc.HostCall(inst);
    if (!conf.wall_clock_cntpct) {
        code.UpdateTicks();
    }
    UserCallback<&A64::UserCallbacks::GetCNTPCT>().EmitCall(code);
}

void A64EmitX64::EmitA64GetCTR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.ctr_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetDCZID(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg32 result = ctx.reg_alloc.ScratchGpr().cvt32();
    code.mov(result, conf.dczid_el0);
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.tpidr_el0) {
        code.mov(result, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, tpidr_el0)]);
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64GetTPIDRRO(A64EmitContext& ctx, IR::Inst* inst) {
    const Xbyak::Reg64 result = ctx.reg_alloc.ScratchGpr();
    if (conf.tpidrro_el0) {
        code.mov(result, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, tpidrro_el0)]);
        code.mov(result, qword[result]);
    } else {
        code.xor_(result.cvt32(), result.cvt32());
    }
    ctx.reg_alloc.DefineValue(inst, result);
}

void A64EmitX64::EmitA64SetTPIDR(A64EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const Xbyak::Reg64 value = ctx.reg_alloc.UseGpr(args[0]);
    const Xbyak::Reg64 addr = ctx.reg_alloc.ScratchGpr();
    if (conf.tpidr_el0) {
        code.mov(addr, qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, tpidr_el0)]);
        code.mov(qword[addr], value);
    }
}

std::string A64EmitX64::LocationDescriptorToFriendlyName(const IR::LocationDescriptor& ir_descriptor) const {
    const A64::LocationDescriptor descriptor{ir_descriptor};
    return fmt::format("a64_{:016X}_fpcr{:08X}",
                       descriptor.PC(),
                       descriptor.FPCR().Value());
}

void A64EmitX64::EmitTerminalImpl(IR::Term::Interpret terminal, IR::LocationDescriptor, bool) {
    code.SwitchMxcsrOnExit();
    UserCallback<&A64::UserCallbacks::InterpreterFallback>().EmitCall(code, [&](RegList param) {
        code.mov(param[0], A64::LocationDescriptor{terminal.next}.PC());
        code.mov(qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, pc)], param[0]);
        code.mov(param[1].cvt32(), terminal.num_instructions);
    });
    code.ReturnFromRunCode(true);  // TODO: Check cycles
}

void A64EmitX64::EmitTerminalImpl(IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    code.ReturnFromRunCode();
}

std::optional<IR::LocationDescriptor> A64EmitX64::PlainJumpTarget(const IR::Terminal& terminal, bool is_single_step) const {
    if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        return std::nullopt;
    }
    if (const auto* const link = boost::get<IR::Term::LinkBlockFast>(&terminal)) {
        return link->next;
    }
    const auto* const link = boost::get<IR::Term::LinkBlock>(&terminal);
    // Every loop has a jump back, and a halt is noticed there.
    if (link && !conf.enable_cycle_counting && A64::LocationDescriptor{link->next}.PC() >= end_pc) {
        return link->next;
    }
    return std::nullopt;
}

void A64EmitX64::EmitLinkOrReturn(const IR::LocationDescriptor& target, Link link, IR::Cond cond) {
    EmitLink(target, link, cond);
    code.EnterCold();
    const u8* const fallback = code.getCurr();
    EmitReturnToDispatchAt(target);
    code.LeaveCold();
    new_links.back().fallback_offset = static_cast<u32>(fallback - code.getCode());
    if (link != Link::Jmp && link != Link::Conditional) {
        code.jmp(fallback, code.T_NEAR);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlock terminal, IR::LocationDescriptor, bool is_single_step) {
    if (const auto target = PlainJumpTarget(terminal, is_single_step)) {
        EmitLinkOrReturn(*target, Link::Jmp);
    } else if (!conf.HasOptimization(OptimizationFlag::BlockLinking) || is_single_step) {
        EmitReturnToDispatchAt(terminal.next);
    } else if (conf.enable_cycle_counting) {
        code.cmp(qword[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, cycles_remaining)], 0);
        EmitLinkOrReturn(terminal.next, Link::Jg);
    } else {
        code.cmp(dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, halt_reason)], 0);
        EmitLinkOrReturn(terminal.next, Link::Jz);
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::LinkBlockFast terminal, IR::LocationDescriptor, bool is_single_step) {
    if (const auto target = PlainJumpTarget(terminal, is_single_step)) {
        EmitLinkOrReturn(*target, Link::Jmp);
    } else {
        EmitReturnToDispatchAt(terminal.next);
    }
}

void A64EmitX64::EmitBranches(IR::Cond cond, const IR::Terminal& then_, const IR::Terminal& else_, IR::LocationDescriptor initial_location, bool is_single_step) {
    if (const auto target = PlainJumpTarget(then_, is_single_step)) {
        EmitLinkOrReturn(*target, Link::Conditional, cond);
        EmitTerminal(else_, initial_location, is_single_step);
        return;
    }
    if (const auto target = PlainJumpTarget(else_, is_single_step)) {
        EmitLinkOrReturn(*target, Link::Conditional, Opposite(cond));
        EmitTerminal(then_, initial_location, is_single_step);
        return;
    }
    Xbyak::Label pass;
    EmitJump(cond, pass);
    EmitTerminal(else_, initial_location, is_single_step);
    code.L(pass);
    EmitTerminal(then_, initial_location, is_single_step);
}

void A64EmitX64::EmitReturnToDispatchAt(const IR::LocationDescriptor& location) {
    code.mov(rax, A64::LocationDescriptor{location}.PC());
    code.mov(qword[r15 - A64JitState::PointerBias + offsetof(A64JitState, pc)], rax);
    code.ReturnFromRunCode();
}

void A64EmitX64::EmitTerminalImpl(IR::Term::PopRSBHint, IR::LocationDescriptor, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) || is_single_step) {
        code.ReturnFromRunCode();
        return;
    }

    code.jmp(terminal_handler_pop_rsb_hint);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::FastDispatchHint, IR::LocationDescriptor, bool is_single_step) {
    if (!conf.HasOptimization(OptimizationFlag::FastDispatch) || is_single_step) {
        code.ReturnFromRunCode();
        return;
    }

    code.jmp(terminal_handler_fast_dispatch_hint);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    switch (terminal.if_) {
    case IR::Cond::AL:
    case IR::Cond::NV:
        EmitTerminal(terminal.then_, initial_location, is_single_step);
        break;
    default:
        const IR::Cond cond = LoadFlagsForCond(code, terminal_flags, terminal.if_);
        terminal_flags.Forget();
        EmitBranches(cond, terminal.then_, terminal.else_, initial_location, is_single_step);
        break;
    }
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    IR::Cond cond = IR::Cond::NE;
    if (terminal_flags.check_bit) {
        cond = *terminal_flags.check_bit;
    } else {
        code.cmp(code.byte[rsp + ABI_SHADOW_SPACE + offsetof(StackLayout, check_bit)], u8(0));
    }
    terminal_flags.Forget();
    EmitBranches(cond, terminal.then_, terminal.else_, initial_location, is_single_step);
}

void A64EmitX64::EmitTerminalImpl(IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    terminal_flags.Forget();
    code.cmp(dword[r15 - A64JitState::PointerBias + offsetof(A64JitState, halt_reason)], 0);
    code.jne(code.GetForceReturnFromRunCodeAddress());
    EmitTerminal(terminal.else_, initial_location, is_single_step);
}

}  // namespace Dynarmic::Backend::X64
