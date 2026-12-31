/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/macro/concatenate_tokens.hpp>

#define AxxEmitX64 CONCATENATE_TOKENS(Axx, EmitX64)
#define AxxEmitContext CONCATENATE_TOKENS(Axx, EmitContext)
#define AxxJitState CONCATENATE_TOKENS(Axx, JitState)
#define AxxUserConfig Axx::UserConfig

namespace {
using Vector = std::array<u64, 2>;
}

std::optional<DoNotFastmemMarker> AxxEmitX64::ShouldFastmem(AxxEmitContext& ctx, IR::Inst* inst) const {
    if (!conf.fastmem_pointer || !supports_fastmem) {
        return std::nullopt;
    }

    const auto marker = std::make_tuple(ctx.Location(), inst->GetName());
    if (IsKeptFromFastmem(marker)) {
        return std::nullopt;
    }
    return marker;
}

FakeCall AxxEmitX64::FastmemCallback(u64 rip_) {
    const auto iter = FastmemPatches().find(rip_);

    if (iter == FastmemPatches().end()) {
        fmt::print("dynarmic: Segfault happened within JITted code at rip = {:016x}\n", rip_);
        fmt::print("Segfault wasn't at a fastmem patch location!\n");
        fmt::print("Now dumping code.......\n\n");
        Common::DumpDisassembledX64((void*)(rip_ & ~u64(0xFFF)), 0x1000);
        ASSERT_FALSE("iter != fastmem_patch_info.end()");
    }

    FakeCall result{
        .call_rip = iter->second.callback,
        .ret_rip = iter->second.resume_rip,
    };

    if (iter->second.recompile) {
        KeepFromFastmem(iter->second.marker);
    }

    return result;
}

void AxxEmitX64::EmitDirectAccessFallback(AxxEmitContext& ctx, const void* access, Xbyak::Reg64 vaddr, s32 offset, void (*fallback)(), const DoNotFastmemMarker& marker) {
    const u64 rip = mcl::bit_cast<u64>(access);
    FastmemPatchInfo patch{
        .resume_rip = code.getCurr<u64>(),
        .callback = mcl::bit_cast<u64>(fallback),
        .marker = marker,
        .recompile = conf.recompile_on_fastmem_failure,
    };
    if (offset == 0) {
        AddFastmemPatch(rip, patch);
        return;
    }
    // The fallback takes the whole address, and the register goes on to be used without the offset.
    ctx.deferred_emits.emplace_back([=, this]() mutable {
        const u64 resume = patch.resume_rip;
        patch.callback = code.getCurr<u64>();
        code.lea(vaddr, ptr[vaddr + offset]);
        code.jmp(mcl::bit_cast<const void*>(fallback), code.T_NEAR);
        patch.resume_rip = code.getCurr<u64>();
        code.lea(vaddr, ptr[vaddr - offset]);
        code.jmp(mcl::bit_cast<const void*>(resume), code.T_NEAR);
        AddFastmemPatch(rip, patch);
    });
}

template<std::size_t bitsize>
void AxxEmitX64::EmitVectorRead(AxxEmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args) {
    const s32 offset = ctx.folds.Of(inst).address_offset;
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
    const Xbyak::RegExp source = EmitDirectVAddr(ctx, vaddr, offset);
    const void* const access = code.getCurr();
    if constexpr (bitsize == 32) {
        code.movss(result, dword[source]);
    } else {
        code.movq(result, qword[source]);
    }
    const Xbyak::Reg64 value = vaddr.getIdx() == rax.getIdx() ? rcx : rax;
    const auto fallback = read_fallbacks[std::make_tuple(false, bitsize, vaddr.getIdx(), value.getIdx())];
    EmitVectorAccessFallback(ctx, access, vaddr, offset, value, fallback, DoNotFastmemMarker{ctx.Location(), inst->GetName()}, {}, [=, this] {
        code.movq(result, value);
    });
    ctx.reg_alloc.DefineValue(inst, result);
}

template<std::size_t bitsize>
void AxxEmitX64::EmitVectorWrite(AxxEmitContext& ctx, IR::Inst* inst, RegAlloc::ArgumentInfo& args) {
    const s32 offset = ctx.folds.Of(inst).address_offset;
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const Xbyak::Xmm source = ctx.reg_alloc.UseXmm(args[2]);
    const Xbyak::RegExp destination = EmitDirectVAddr(ctx, vaddr, offset);
    const void* const access = code.getCurr();
    if constexpr (bitsize == 32) {
        code.movss(dword[destination], source);
    } else {
        code.movq(qword[destination], source);
    }
    const Xbyak::Reg64 value = vaddr.getIdx() == rax.getIdx() ? rcx : rax;
    const auto fallback = write_fallbacks[std::make_tuple(false, bitsize, vaddr.getIdx(), value.getIdx())];
    EmitVectorAccessFallback(ctx, access, vaddr, offset, value, fallback, DoNotFastmemMarker{ctx.Location(), inst->GetName()}, [=, this] {
        code.movq(value, source);
    },
                             {});
}

void AxxEmitX64::EmitVectorAccessFallback(AxxEmitContext& ctx, const void* access, Xbyak::Reg64 vaddr, s32 offset, Xbyak::Reg64 value, void (*fallback)(), const DoNotFastmemMarker& marker, std::function<void()> before, std::function<void()> after) {
    FastmemPatchInfo patch{
        .resume_rip = code.getCurr<u64>(),
        .callback = 0,
        .marker = marker,
        .recompile = conf.recompile_on_fastmem_failure,
    };
    // Nothing here changes the processor's flags.
    ctx.deferred_emits.emplace_back([=, this]() mutable {
        patch.callback = code.getCurr<u64>();
        code.push(value);
        if (before) {
            before();
        }
        if (offset != 0) {
            code.lea(vaddr, ptr[vaddr + offset]);
        }
        code.call(mcl::bit_cast<const void*>(fallback));
        if (offset != 0) {
            code.lea(vaddr, ptr[vaddr - offset]);
        }
        if (after) {
            after();
        }
        code.pop(value);
        code.ret();
        AddFastmemPatch(mcl::bit_cast<u64>(access), patch);
    });
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryRead(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());
    // Ordered writes are full barriers and x64 loads are acquires, so only the atomicity of 128 bits needs a locked read.
    const bool needs_locked_read = ordered && bitsize == 128;
    const InstructionFold& fold = ctx.folds.Of(inst);
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (fold.is_vector) {
            EmitVectorRead<bitsize>(ctx, inst, args);
            return;
        }
    }
    const std::optional<DoNotFastmemMarker> fastmem_marker = fold.is_direct_access ? DoNotFastmemMarker{ctx.Location(), inst->GetName()} : ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            code.CallFunction(memory_read_128);
            ctx.reg_alloc.DefineValue(inst, xmm1);
        } else {
            ctx.reg_alloc.HostCall(inst, {}, args[1]);
            if (ordered) {
                code.mfence();
            }
            UserCallback<callback>().EmitCall(code);
            code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ScratchGpr().getIdx();

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling;
        const auto src_ptr = fold.is_direct_access ? EmitDirectVAddr(ctx, vaddr, fold.address_offset) : EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, needs_locked_read);

        if (fold.is_direct_access) {
            EmitDirectAccessFallback(ctx, location, vaddr, fold.address_offset, wrapped_fn, *fastmem_marker);
        } else {
            ctx.deferred_emits.emplace_back([=, this, &ctx] {
                code.L(*abort);
                code.call(wrapped_fn);

                AddFastmemPatch(
                    mcl::bit_cast<u64>(location),
                    FastmemPatchInfo{
                        mcl::bit_cast<u64>(code.getCurr()),
                        mcl::bit_cast<u64>(wrapped_fn),
                        *fastmem_marker,
                        conf.recompile_on_fastmem_failure,
                    });

                EmitCheckMemoryAbort(ctx, inst, end.get());
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto src_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, needs_locked_read);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitMemoryWrite(AxxEmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());
    const InstructionFold& fold = ctx.folds.Of(inst);
    if constexpr (bitsize == 32 || bitsize == 64) {
        if (fold.is_direct_access && !ordered && args[2].IsInXmm()) {
            EmitVectorWrite<bitsize>(ctx, inst, args);
            return;
        }
    }
    const std::optional<DoNotFastmemMarker> fastmem_marker = fold.is_direct_access ? DoNotFastmemMarker{ctx.Location(), inst->GetName()} : ShouldFastmem(ctx, inst);

    if (!conf.page_table && !fastmem_marker) {
        // Neither fastmem nor page table: Use callbacks
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.Use(args[1], ABI_PARAM2);
            ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
            ctx.reg_alloc.EndOfAllocScope();
            ctx.reg_alloc.HostCall(nullptr);
            code.CallFunction(memory_write_128);
        } else {
            ctx.reg_alloc.HostCall(nullptr, {}, args[1], args[2]);
            UserCallback<callback>().EmitCall(code);
        }
        if (ordered) {
            code.mfence();
        }
        EmitCheckMemoryAbort(ctx, inst);
        return;
    }

    if (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const int value_idx = bitsize == 128
                            ? ctx.reg_alloc.UseXmm(args[2]).getIdx()
                            : (ordered ? ctx.reg_alloc.UseScratchGpr(args[2]).getIdx() : ctx.reg_alloc.UseGpr(args[2]).getIdx());
    if (bitsize != 128 && fold.address_offset != 0 && value_idx == vaddr.getIdx()) {
        // The fallback changes the address and needs the value as it is.
        const Xbyak::Reg64 address = ctx.reg_alloc.ScratchGpr();
        code.mov(address, vaddr);
        vaddr = address;
    }

    const auto wrapped_fn = write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();

    if (fastmem_marker) {
        // Use fastmem
        bool require_abort_handling;
        const auto dest_ptr = fold.is_direct_access ? EmitDirectVAddr(ctx, vaddr, fold.address_offset) : EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        const auto location = EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);

        if (fold.is_direct_access) {
            EmitDirectAccessFallback(ctx, location, vaddr, fold.address_offset, wrapped_fn, *fastmem_marker);
        } else {
            ctx.deferred_emits.emplace_back([=, this, &ctx] {
                code.L(*abort);
                code.call(wrapped_fn);

                AddFastmemPatch(
                    mcl::bit_cast<u64>(location),
                    FastmemPatchInfo{
                        mcl::bit_cast<u64>(code.getCurr()),
                        mcl::bit_cast<u64>(wrapped_fn),
                        *fastmem_marker,
                        conf.recompile_on_fastmem_failure,
                    });

                EmitCheckMemoryAbort(ctx, inst, end.get());
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        // Use page table
        ASSERT(conf.page_table);
        const auto dest_ptr = EmitVAddrLookup(code, ctx, bitsize, *abort, vaddr);
        EmitWriteMemoryMov<bitsize>(code, dest_ptr, value_idx, ordered);

        ctx.deferred_emits.emplace_back([=, this, &ctx] {
            code.L(*abort);
            code.call(wrapped_fn);
            EmitCheckMemoryAbort(ctx, inst, end.get());
            code.jmp(*end, code.T_NEAR);
        });
    }
    code.L(*end);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[2].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        ctx.reg_alloc.HostCall(inst, {}, args[1]);

        code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], u8(1));
        EmitLoadUserConfig(code.ABI_PARAM1);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr) -> T {
                return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.ZeroExtendFrom(bitsize, code.ABI_RETURN);
    } else {
        const Xbyak::Xmm result = ctx.reg_alloc.ScratchXmm();
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(nullptr);

        code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], u8(1));
        EmitLoadUserConfig(code.ABI_PARAM1);
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        if (ordered) {
            code.mfence();
        }
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& ret) {
                ret = conf.global_monitor->ReadAndMark<Vector>(conf.processor_id, vaddr, [&]() -> Vector {
                    return (conf.callbacks->*callback)(vaddr);
                });
            });
        code.movups(result, xword[rsp + ABI_SHADOW_SPACE]);
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);

        ctx.reg_alloc.DefineValue(inst, result);
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemory(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor != nullptr);
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    const bool ordered = IsOrdered(args[3].GetImmediateAccType());

    if constexpr (bitsize != 128) {
        ctx.reg_alloc.HostCall(inst, {}, args[1], args[2]);
    } else {
        ctx.reg_alloc.Use(args[1], ABI_PARAM2);
        ctx.reg_alloc.Use(args[2], HostLoc::XMM1);
        ctx.reg_alloc.EndOfAllocScope();
        ctx.reg_alloc.HostCall(inst);
    }

    Xbyak::Label end;

    code.mov(code.ABI_RETURN, u32(1));
    code.cmp(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], u8(0));
    code.je(end);
    code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], u8(0));
    EmitLoadUserConfig(code.ABI_PARAM1);
    if constexpr (bitsize != 128) {
        using T = mcl::unsigned_integer_of_size<bitsize>;

        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, T value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                                    [&](T expected) -> bool {
                                                                        return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                    })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
    } else {
        ctx.reg_alloc.AllocStackSpace(16 + ABI_SHADOW_SPACE);
        code.lea(code.ABI_PARAM3, ptr[rsp + ABI_SHADOW_SPACE]);
        code.movaps(xword[code.ABI_PARAM3], xmm1);
        code.CallLambda(
            [](AxxUserConfig& conf, Axx::VAddr vaddr, Vector& value) -> u32 {
                return conf.global_monitor->DoExclusiveOperation<Vector>(conf.processor_id, vaddr,
                                                                         [&](Vector expected) -> bool {
                                                                             return (conf.callbacks->*callback)(vaddr, value, expected);
                                                                         })
                         ? 0
                         : 1;
            });
        if (ordered) {
            code.mfence();
        }
        ctx.reg_alloc.ReleaseStackSpace(16 + ABI_SHADOW_SPACE);
    }
    code.L(end);

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveReadMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!supports_fastmem) {
        EmitExclusiveReadMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    if constexpr (ordered && bitsize == 128) {
        // Required for atomic 128-bit loads/stores
        ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
        ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
    }

    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const int value_idx = bitsize == 128 ? ctx.reg_alloc.ScratchXmm().getIdx() : ctx.reg_alloc.ScratchGpr().getIdx();
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();
    const Xbyak::Reg64 tmp2 = ctx.reg_alloc.ScratchGpr();

    const auto wrapped_fn = read_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value_idx)];

    const auto fastmem_marker = ShouldFastmem(ctx, inst);
    const bool by_value = bitsize != 128 && fastmem_marker && args[2].GetImmediateAccType() == IR::AccType::ATOMICBYVALUE;

    if (by_value) {
        code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveByValue);
        code.mov(qword[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_address)], vaddr);
    } else {
        EmitExclusiveLock(code, conf, tmp, tmp2.cvt32());

        code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveMonitored);
        EmitLoadMonitorAddressPointer(tmp);
        code.mov(qword[tmp], vaddr);
    }

    if (fastmem_marker) {
        SharedLabel abort = GenSharedLabel(), end = GenSharedLabel();
        bool require_abort_handling = false;

        const auto src_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling);

        // The locked read of a monitored address also keeps it behind the write to the monitor.
        const auto location = EmitReadMemoryMov<bitsize>(code, value_idx, src_ptr, !by_value);

        AddFastmemPatch(
            mcl::bit_cast<u64>(location),
            FastmemPatchInfo{
                mcl::bit_cast<u64>(code.getCurr()),
                mcl::bit_cast<u64>(wrapped_fn),
                *fastmem_marker,
                conf.recompile_on_exclusive_fastmem_failure,
            });

        code.L(*end);

        if (require_abort_handling) {
            ctx.deferred_emits.emplace_back([=, this] {
                code.L(*abort);
                code.call(wrapped_fn);
                code.jmp(*end, code.T_NEAR);
            });
        }
    } else {
        code.call(wrapped_fn);
    }

    if (by_value) {
        code.mov(qword[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_value)], Xbyak::Reg64{value_idx});
    } else {
        EmitLoadMonitorValuePointer(tmp);
        EmitWriteMemoryMov<bitsize>(code, tmp, value_idx, false);

        EmitExclusiveUnlock(code, conf, tmp, tmp2.cvt32());
    }

    if constexpr (bitsize == 128) {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Xmm{value_idx});
    } else {
        ctx.reg_alloc.DefineValue(inst, Xbyak::Reg64{value_idx});
    }

    EmitCheckMemoryAbort(ctx, inst);
}

template<std::size_t bitsize, auto callback>
void AxxEmitX64::EmitExclusiveWriteMemoryInline(AxxEmitContext& ctx, IR::Inst* inst) {
    ASSERT(conf.global_monitor && conf.fastmem_pointer);
    if (!supports_fastmem) {
        EmitExclusiveWriteMemory<bitsize, callback>(ctx, inst);
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    constexpr bool ordered = true;

    const auto value = [&] {
        if constexpr (bitsize == 128) {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RBX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RCX);
            ctx.reg_alloc.ScratchGpr(HostLoc::RDX);
            return ctx.reg_alloc.UseXmm(args[2]);
        } else {
            ctx.reg_alloc.ScratchGpr(HostLoc::RAX);
            return ctx.reg_alloc.UseGpr(args[2]);
        }
    }();
    const Xbyak::Reg64 vaddr = ctx.reg_alloc.UseGpr(args[1]);
    const Xbyak::Reg32 status = ctx.reg_alloc.ScratchGpr().cvt32();
    const Xbyak::Reg64 tmp = ctx.reg_alloc.ScratchGpr();

    const auto wrapped_fn = exclusive_write_fallbacks[std::make_tuple(ordered, bitsize, vaddr.getIdx(), value.getIdx())];

    const auto fastmem_marker = ShouldFastmem(ctx, inst);

    // Writes the value if memory still holds the one in rax (rdx:rax for 128 bits).
    const auto emit_compare_and_swap = [&](SharedLabel end) {
        if (fastmem_marker) {
            SharedLabel abort = GenSharedLabel();
            bool require_abort_handling = false;

            const auto dest_ptr = EmitFastmemVAddr(code, ctx, *abort, vaddr, require_abort_handling, tmp);

            const auto location = code.getCurr();

            if constexpr (bitsize == 128) {
                code.lock();
                code.cmpxchg16b(ptr[dest_ptr]);
            } else {
                switch (bitsize) {
                case 8:
                    code.lock();
                    code.cmpxchg(code.byte[dest_ptr], value.cvt8());
                    break;
                case 16:
                    code.lock();
                    code.cmpxchg(word[dest_ptr], value.cvt16());
                    break;
                case 32:
                    code.lock();
                    code.cmpxchg(dword[dest_ptr], value.cvt32());
                    break;
                case 64:
                    code.lock();
                    code.cmpxchg(qword[dest_ptr], value.cvt64());
                    break;
                default:
                    UNREACHABLE();
                }
            }

            code.setnz(status.cvt8());

            ctx.deferred_emits.emplace_back([=, this] {
                code.L(*abort);
                code.call(wrapped_fn);

                AddFastmemPatch(
                    mcl::bit_cast<u64>(location),
                    FastmemPatchInfo{
                        mcl::bit_cast<u64>(code.getCurr()),
                        mcl::bit_cast<u64>(wrapped_fn),
                        *fastmem_marker,
                        conf.recompile_on_exclusive_fastmem_failure,
                    });

                code.cmp(al, 0);
                code.setz(status.cvt8());
                code.movzx(status.cvt32(), status.cvt8());
                code.jmp(*end, code.T_NEAR);
            });
        } else {
            code.call(wrapped_fn);
            code.cmp(al, 0);
            code.setz(status.cvt8());
            code.movzx(status.cvt32(), status.cvt8());
        }
    };

    Xbyak::Label monitored, done;
    code.mov(status, u32(1));

    if constexpr (bitsize != 128) {
        SharedLabel end = GenSharedLabel();
        Xbyak::Label reserved, unreserved;

        code.cmp(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveByValue);
        code.jne(monitored, code.T_NEAR);
        code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveNone);
        code.cmp(qword[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_address)], vaddr);
        code.jne(done, code.T_NEAR);

        // Monitored reservations of the address end before the write, as with a monitored write. One of this processor
        // is from an earlier read and ends too.
        code.mov(tmp, mcl::bit_cast<u64>(GetExclusiveMonitorAddressPointer(conf.global_monitor, 0)));
        const size_t processor_count = GetExclusiveMonitorProcessorCount(conf.global_monitor);
        for (size_t index = 0; index < processor_count; ++index) {
            code.cmp(qword[tmp + index * sizeof(VAddr)], vaddr);
            code.je(reserved);
        }
        code.jmp(unreserved);
        code.L(reserved);
        EmitExclusiveTestAndClear(code, conf, vaddr, tmp, rax);
        code.L(unreserved);

        code.mov(rax, qword[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_value)]);
        emit_compare_and_swap(end);
        code.L(*end);
        code.jmp(done, code.T_NEAR);
    }

    code.L(monitored);
    SharedLabel unlock = GenSharedLabel();
    EmitExclusiveLock(code, conf, tmp, eax);

    EmitLoadMonitorAddressPointer(tmp);
    code.cmp(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveNone);
    code.je(*unlock, code.T_NEAR);
    code.cmp(qword[tmp], vaddr);
    code.jne(*unlock, code.T_NEAR);

    EmitExclusiveTestAndClear(code, conf, vaddr, tmp, rax);

    code.mov(code.byte[r15 - AxxJitState::PointerBias + offsetof(AxxJitState, exclusive_state)], ExclusiveNone);
    EmitLoadMonitorValuePointer(tmp);

    if constexpr (bitsize == 128) {
        code.mov(rax, qword[tmp + 0]);
        code.mov(rdx, qword[tmp + 8]);
        if (code.HasHostFeature(HostFeature::SSE41)) {
            code.movq(rbx, value);
            code.pextrq(rcx, value, 1);
        } else {
            code.movaps(xmm0, value);
            code.movq(rbx, xmm0);
            code.punpckhqdq(xmm0, xmm0);
            code.movq(rcx, xmm0);
        }
    } else {
        EmitReadMemoryMov<bitsize>(code, rax.getIdx(), tmp, false);
    }

    emit_compare_and_swap(unlock);
    code.L(*unlock);
    EmitExclusiveUnlock(code, conf, tmp, eax);
    code.L(done);

    ctx.reg_alloc.DefineValue(inst, status);

    EmitCheckMemoryAbort(ctx, inst);
}

#undef AxxEmitX64
#undef AxxEmitContext
#undef AxxJitState
#undef AxxUserConfig
