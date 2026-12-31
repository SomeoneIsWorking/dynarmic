/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include <boost/icl/interval_set.hpp>
#include <fmt/format.h>
#include <mcl/assert.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/scope_exit.hpp>

#include "dynarmic/backend/x64/a64_emit_x64.h"
#include "dynarmic/backend/x64/a64_jitstate.h"
#include "dynarmic/backend/x64/block_of_code.h"
#include "dynarmic/backend/x64/devirtualize.h"
#include "dynarmic/backend/x64/exclusive_monitor_friend.h"
#include "dynarmic/backend/x64/jitstate_info.h"
#include "dynarmic/common/atomic.h"
#include "dynarmic/common/x64_disassemble.h"
#include "dynarmic/frontend/A64/flag_liveness.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::A64 {

using namespace Backend::X64;

static RunCodeCallbacks GenRunCodeCallbacks(A64::UserCallbacks* cb, CodePtr (*LookupBlock)(void* jit), const A64::UserConfig& conf) {
    return RunCodeCallbacks{
        std::make_unique<StateCallback>(LookupBlock, offsetof(A64JitState, jit) - A64JitState::PointerBias),
        std::make_unique<StateCallback>(Devirtualize<&A64::UserCallbacks::AddTicks>(cb), offsetof(A64JitState, callbacks) - A64JitState::PointerBias),
        std::make_unique<StateCallback>(Devirtualize<&A64::UserCallbacks::GetTicksRemaining>(cb), offsetof(A64JitState, callbacks) - A64JitState::PointerBias),
        conf.enable_cycle_counting,
    };
}

static std::function<void(BlockOfCode&)> GenRCP(const A64::UserConfig& conf) {
    return [conf](BlockOfCode& code) {
        if (conf.page_table) {
            code.mov(code.r14, mcl::bit_cast<u64>(conf.page_table));
        }
        if (HasFastmemBase(conf)) {
            code.mov(code.r13, *conf.fastmem_pointer);
        }
    };
}

static Optimization::PolyfillOptions GenPolyfillOptions(const BlockOfCode& code) {
    return Optimization::PolyfillOptions{
        .sha256 = !code.HasHostFeature(HostFeature::SHA),
        .vector_multiply_widen = true,
    };
}

struct Translations::Impl final {
    Impl(UserConfig conf, CodePtr (*lookup_block)(void* jit))
            : conf(conf)
            , block_of_code(GenRunCodeCallbacks(conf.callbacks, lookup_block, this->conf), JitStateInfo{A64JitState{}}, conf.code_cache_size, GenRCP(this->conf))
            , emitter(block_of_code, this->conf)
            , polyfill_options(GenPolyfillOptions(block_of_code))
            , next_region(FirstRegion()) {
        ASSERT(conf.page_table_address_space_bits >= 12 && conf.page_table_address_space_bits <= 64);
    }

    /// Null when there is no room left: all processors then have to leave the code for `ClearWhenFull`.
    /// `translated(spent)` is called when this call translated the block.
    template<typename Translated>
    CodePtr GetBlock(IR::LocationDescriptor location, UserCallbacks& callbacks, Translated translated) {
        A64EmittedBlocks& blocks = emitter.Blocks();
        for (;;) {
            u64 generation;
            {
                const std::shared_lock lock{blocks.mutex};
                if (const auto block = emitter.GetBasicBlock(location)) {
                    return block->entrypoint;
                }
                generation = blocks.generation;
            }

            const auto begin = std::chrono::steady_clock::now();
            const std::shared_lock emitting_lock{emitting};
            IR::Block ir_block = MakeBlock(location, callbacks);
            const bool flags_end_with_block = DoFlagsEndWith(ir_block, callbacks);
            const Worker worker{*this};
            if (!worker.HasRoom()) {
                is_full = true;
                return nullptr;
            }
            const auto emitted = worker->emitter.Emit(ir_block, flags_end_with_block);

            std::unique_lock lock{blocks.mutex};
            if (const auto block = emitter.GetBasicBlock(location)) {
                worker->emitter.Discard(emitted);
                return block->entrypoint;
            }
            if (generation != blocks.generation) {
                // The code may have changed after it was read.
                worker->emitter.Discard(emitted);
                continue;
            }
            worker->emitter.Publish(emitted);
            code_size += emitted.descriptor.size;
            lock.unlock();
            translated(std::chrono::steady_clock::now() - begin);
            return emitted.descriptor.entrypoint;
        }
    }

    /// For a processor that runs no code.
    void ClearWhenFull() {
        if (!is_full) {
            return;
        }
        const std::lock_guard no_processor_runs{running};
        const std::lock_guard no_thread_emits{emitting};
        const std::lock_guard lock{emitter.Blocks().mutex};
        if (is_full) {
            emitter.ClearCache();
            idle_workers.clear();
            next_region = FirstRegion();
            code_size = 0;
            is_full = false;
        }
    }

    void Clear() {
        is_full = true;
        HaltAll();
    }

    void InvalidateRange(u64 start_address, size_t length) {
        {
            boost::icl::interval_set<u64> ranges;
            ranges.add(boost::icl::discrete_interval<u64>::closed(start_address, start_address + length - 1));
            const std::lock_guard lock{emitter.Blocks().mutex};
            emitter.InvalidateCacheRanges(ranges);
        }
        HaltAll();
    }

    void Add(A64JitState& state) {
        const std::lock_guard lock{states_mutex};
        states.push_back(&state);
    }

    void Remove(A64JitState& state) {
        const std::lock_guard lock{states_mutex};
        std::erase(states, &state);
    }

    void HaltAll() {
        const std::lock_guard lock{states_mutex};
        for (A64JitState* state : states) {
            Atomic::Or(&state->halt_reason, static_cast<u32>(HaltReason::CacheInvalidation));
        }
    }

    const UserConfig conf;
    BlockOfCode block_of_code;
    /// Emitted what all blocks need, and looks blocks up.
    A64EmitX64 emitter;
    const Optimization::PolyfillOptions polyfill_options;

    /// Held shared by every processor that runs code.
    std::shared_mutex running;
    std::atomic<bool> is_full = false;
    std::atomic<size_t> code_size = 0;

private:
    static constexpr size_t region_size = 8 * 1024 * 1024;
    static constexpr size_t minimum_remaining_code_size = 1 * 1024 * 1024;

    struct WorkerCode {
        WorkerCode(BlockOfCode& primary_code, const A64EmitX64& primary)
                : code(primary_code), emitter(code, primary) {}
        BlockOfCode code;
        A64EmitX64 emitter;
    };

    /// An emitter of the calling thread's own for a while.
    class Worker {
    public:
        explicit Worker(Impl& owner)
                : owner(owner) {
            {
                const std::lock_guard lock{owner.workers_mutex};
                if (!owner.idle_workers.empty()) {
                    worker = std::move(owner.idle_workers.back());
                    owner.idle_workers.pop_back();
                }
            }
            if (!worker) {
                worker = std::make_unique<WorkerCode>(owner.block_of_code, owner.emitter);
            }
        }
        ~Worker() {
            const std::lock_guard lock{owner.workers_mutex};
            owner.idle_workers.push_back(std::move(worker));
        }
        Worker(const Worker&) = delete;
        Worker& operator=(const Worker&) = delete;

        bool HasRoom() const {
            if (worker->code.SpaceRemaining() >= minimum_remaining_code_size) {
                return true;
            }
            const std::lock_guard lock{owner.workers_mutex};
            if (owner.next_region + region_size > owner.block_of_code.GetTotalCodeSize()) {
                return false;
            }
            worker->code.SetRegion(owner.next_region, region_size);
            owner.next_region += region_size;
            return true;
        }

        WorkerCode* operator->() const { return worker.get(); }

    private:
        Impl& owner;
        std::unique_ptr<WorkerCode> worker;
    };

    size_t FirstRegion() const {
        return static_cast<size_t>(static_cast<const u8*>(block_of_code.GetCodeBegin()) - block_of_code.getCode());
    }

    IR::Block MakeBlock(IR::LocationDescriptor location, UserCallbacks& callbacks) const {
        const auto get_code = [&callbacks](u64 vaddr) { return callbacks.MemoryReadCode(vaddr); };
        IR::Block ir_block = A64::Translate(A64::LocationDescriptor{location}, get_code,
                                            {conf.define_unpredictable_behaviour, conf.wall_clock_cntpct});
        Optimization::PolyfillPass(ir_block, polyfill_options);
        Optimization::A64CallbackConfigPass(ir_block, conf);
        Optimization::NamingPass(ir_block);
        if (conf.HasOptimization(OptimizationFlag::GetSetElimination) && !conf.check_halt_on_memory_access) {
            Optimization::A64GetSetElimination(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
            Optimization::ConstantPropagation(ir_block);
            Optimization::DeadCodeElimination(ir_block);
        }
        if (conf.HasOptimization(OptimizationFlag::MiscIROpt)) {
            Optimization::A64MergeInterpretBlocksPass(ir_block, &callbacks);
        }
        Optimization::IdentityRemovalPass(ir_block);
#ifndef NDEBUG
        Optimization::VerificationPass(ir_block);
#endif
        return ir_block;
    }

    /// Whether nothing after the block can tell what flags it left. With cycle counting the user can: it stops anywhere.
    bool DoFlagsEndWith(const IR::Block& block, UserCallbacks& callbacks) const {
        return !conf.enable_cycle_counting && !A64::LocationDescriptor{block.Location()}.SingleStepping()
            && AreFlagsOverwritten(block.GetTerminal(), [&callbacks](u64 vaddr) { return callbacks.MemoryReadCode(vaddr); });
    }

    /// Held shared by every thread that emits code.
    std::shared_mutex emitting;
    std::mutex workers_mutex;
    std::vector<std::unique_ptr<WorkerCode>> idle_workers;
    size_t next_region;

    std::mutex states_mutex;
    std::vector<A64JitState*> states;
};

struct Jit::Impl final {
public:
    Impl(UserConfig conf, std::shared_ptr<Translations> shared)
            : conf(conf)
            , translations(std::move(shared))
            , code(*translations->impl)
            , fast_dispatch_table(std::make_unique<FastDispatchTable>()) {
        ConnectState();
        code.Add(jit_state);
    }

    ~Impl() {
        code.Remove(jit_state);
    }

    HaltReason Run() {
        return Execute([this] {
            const CodePtr current_code_ptr = [this] {
                // RSB optimization
                const u32 new_rsb_ptr = (jit_state.rsb_ptr - 1) & A64JitState::RSBPtrMask;
                if (jit_state.GetUniqueHash() == jit_state.rsb_location_descriptors[new_rsb_ptr]) {
                    jit_state.rsb_ptr = new_rsb_ptr;
                    return reinterpret_cast<CodePtr>(jit_state.rsb_codeptrs[new_rsb_ptr]);
                }

                return GetCurrentBlock();
            }();
            return code.block_of_code.RunCode(&jit_state, current_code_ptr);
        });
    }

    HaltReason Step() {
        return Execute([this] {
            return code.block_of_code.StepCode(&jit_state, GetCurrentSingleStep());
        });
    }

    void ClearCache() {
        code.Clear();
    }

    void InvalidateCacheRange(u64 start_address, size_t length) {
        code.InvalidateRange(start_address, length);
    }

    static CodePtr GetCurrentBlockThunk(void* thisptr) {
        return static_cast<Jit::Impl*>(thisptr)->GetCurrentBlock();
    }

    void Reset() {
        ASSERT(!is_executing);
        const u32 halt_reason = Atomic::Load(&jit_state.halt_reason);
        jit_state = {};
        jit_state.halt_reason = halt_reason;
        ConnectState();
    }

    void HaltExecution(HaltReason hr) {
        Atomic::Or(&jit_state.halt_reason, static_cast<u32>(hr));
    }

    void ClearHalt(HaltReason hr) {
        Atomic::And(&jit_state.halt_reason, ~static_cast<u32>(hr));
    }

    u64 GetSP() const {
        return jit_state.sp;
    }

    void SetSP(u64 value) {
        jit_state.sp = value;
    }

    u64 GetPC() const {
        return jit_state.pc;
    }

    void SetPC(u64 value) {
        jit_state.pc = value;
    }

    u64 GetRegister(size_t index) const {
        if (index == 31)
            return GetSP();
        return jit_state.reg.at(index);
    }

    void SetRegister(size_t index, u64 value) {
        if (index == 31)
            return SetSP(value);
        jit_state.reg.at(index) = value;
    }

    std::array<u64, 31> GetRegisters() const {
        return jit_state.reg;
    }

    void SetRegisters(const std::array<u64, 31>& value) {
        jit_state.reg = value;
    }

    Vector GetVector(size_t index) const {
        return {jit_state.vec.at(index * 2), jit_state.vec.at(index * 2 + 1)};
    }

    void SetVector(size_t index, Vector value) {
        jit_state.vec.at(index * 2) = value[0];
        jit_state.vec.at(index * 2 + 1) = value[1];
    }

    std::array<Vector, 32> GetVectors() const {
        std::array<Vector, 32> ret;
        static_assert(sizeof(ret) == sizeof(jit_state.vec));
        std::memcpy(ret.data(), jit_state.vec.data(), sizeof(jit_state.vec));
        return ret;
    }

    void SetVectors(const std::array<Vector, 32>& value) {
        static_assert(sizeof(value) == sizeof(jit_state.vec));
        std::memcpy(jit_state.vec.data(), value.data(), sizeof(jit_state.vec));
    }

    u32 GetFpcr() const {
        return jit_state.GetFpcr();
    }

    void SetFpcr(u32 value) {
        jit_state.SetFpcr(value);
    }

    u32 GetFpsr() const {
        return jit_state.GetFpsr();
    }

    void SetFpsr(u32 value) {
        jit_state.SetFpsr(value);
    }

    u32 GetPstate() const {
        return jit_state.GetPstate();
    }

    void SetPstate(u32 value) {
        jit_state.SetPstate(value);
    }

    void ClearExclusiveState() {
        jit_state.exclusive_state = 0;
    }

    bool IsExecuting() const {
        return is_executing;
    }

    void DumpDisassembly() const {
        for (const std::string& line : Disassemble()) {
            fmt::print("{}\n", line);
        }
    }

    std::vector<std::string> Disassemble() const {
        const std::shared_lock lock{code.emitter.Blocks().mutex};
        std::vector<std::string> result;
        code.emitter.Registry().ForEach([&](IR::LocationDescriptor, BlockRegistry::Descriptor block) {
            const std::vector<std::string> lines = Common::DisassembleX64(block.entrypoint, block.size);
            result.insert(result.end(), lines.begin(), lines.end());
        });
        return result;
    }

private:
    template<typename RunCode>
    HaltReason Execute(RunCode run_code) {
        ASSERT(!is_executing);
        is_executing = true;
        SCOPE_EXIT {
            this->is_executing = false;
        };

        // Cleared before what it announces is looked at, so that none is missed.
        ClearHalt(HaltReason::CacheInvalidation);
        code.ClearWhenFull();
        const std::shared_lock running{code.running};
        if (const u64 generation = code.emitter.Blocks().generation; generation != known_generation) {
            jit_state.ResetRSB();
            fast_dispatch_table->entries.fill({});
            known_generation = generation;
        }
        return run_code();
    }

    void ConnectState() {
        jit_state.conf = &conf;
        jit_state.callbacks = conf.callbacks;
        jit_state.jit = this;
        jit_state.fast_dispatch_table = fast_dispatch_table.get();
        jit_state.tpidrro_el0 = conf.tpidrro_el0;
        jit_state.tpidr_el0 = conf.tpidr_el0;
        if (conf.global_monitor) {
            jit_state.monitor_address = GetExclusiveMonitorAddressPointer(conf.global_monitor, conf.processor_id);
            jit_state.monitor_value = GetExclusiveMonitorValuePointer(conf.global_monitor, conf.processor_id);
        }
    }

    IR::LocationDescriptor GetCurrentLocation() const {
        return IR::LocationDescriptor{jit_state.GetUniqueHash()};
    }

    CodePtr GetCurrentBlock() {
        return GetBlock(GetCurrentLocation());
    }

    CodePtr GetCurrentSingleStep() {
        return GetBlock(A64::LocationDescriptor{GetCurrentLocation()}.SetSingleStepping(true));
    }

    CodePtr GetBlock(IR::LocationDescriptor location) {
        const auto translated = [&](std::chrono::nanoseconds spent) {
            conf.callbacks->BlockTranslated(location.Value(), spent);
        };
        if (const CodePtr entrypoint = code.GetBlock(location, *conf.callbacks, translated)) {
            return entrypoint;
        }
        code.HaltAll();
        return code.block_of_code.GetForceReturnFromRunCodeAddress();
    }

    bool is_executing = false;

    UserConfig conf;
    A64JitState jit_state;
    const std::shared_ptr<Translations> translations;
    Translations::Impl& code;
    const std::unique_ptr<FastDispatchTable> fast_dispatch_table;
    u64 known_generation = 0;
};

Translations::Translations(UserConfig conf)
        : impl(std::make_unique<Impl>(conf, &Jit::Impl::GetCurrentBlockThunk)) {}

Translations::~Translations() = default;

bool Translations::Translate(u64 location) {
    bool is_new = false;
    impl->GetBlock(IR::LocationDescriptor{location}, *impl->conf.callbacks, [&](std::chrono::nanoseconds) {
        is_new = true;
    });
    return is_new;
}

void Translations::InvalidateCacheRange(u64 start_address, size_t length) {
    impl->InvalidateRange(start_address, length);
}

size_t Translations::CodeSize() const {
    return impl->code_size;
}

Jit::Jit(UserConfig conf)
        : Jit(conf, std::make_shared<Translations>(conf)) {}

Jit::Jit(UserConfig conf, std::shared_ptr<Translations> translations)
        : impl(std::make_unique<Jit::Impl>(conf, std::move(translations))) {}

Jit::~Jit() = default;

HaltReason Jit::Run() {
    return impl->Run();
}

HaltReason Jit::Step() {
    return impl->Step();
}

void Jit::ClearCache() {
    impl->ClearCache();
}

void Jit::InvalidateCacheRange(u64 start_address, size_t length) {
    impl->InvalidateCacheRange(start_address, length);
}

void Jit::Reset() {
    impl->Reset();
}

void Jit::HaltExecution(HaltReason hr) {
    impl->HaltExecution(hr);
}

void Jit::ClearHalt(HaltReason hr) {
    impl->ClearHalt(hr);
}

u64 Jit::GetSP() const {
    return impl->GetSP();
}

void Jit::SetSP(u64 value) {
    impl->SetSP(value);
}

u64 Jit::GetPC() const {
    return impl->GetPC();
}

void Jit::SetPC(u64 value) {
    impl->SetPC(value);
}

u64 Jit::GetRegister(size_t index) const {
    return impl->GetRegister(index);
}

void Jit::SetRegister(size_t index, u64 value) {
    impl->SetRegister(index, value);
}

std::array<u64, 31> Jit::GetRegisters() const {
    return impl->GetRegisters();
}

void Jit::SetRegisters(const std::array<u64, 31>& value) {
    impl->SetRegisters(value);
}

Vector Jit::GetVector(size_t index) const {
    return impl->GetVector(index);
}

void Jit::SetVector(size_t index, Vector value) {
    impl->SetVector(index, value);
}

std::array<Vector, 32> Jit::GetVectors() const {
    return impl->GetVectors();
}

void Jit::SetVectors(const std::array<Vector, 32>& value) {
    impl->SetVectors(value);
}

u32 Jit::GetFpcr() const {
    return impl->GetFpcr();
}

void Jit::SetFpcr(u32 value) {
    impl->SetFpcr(value);
}

u32 Jit::GetFpsr() const {
    return impl->GetFpsr();
}

void Jit::SetFpsr(u32 value) {
    impl->SetFpsr(value);
}

u32 Jit::GetPstate() const {
    return impl->GetPstate();
}

void Jit::SetPstate(u32 value) {
    impl->SetPstate(value);
}

void Jit::ClearExclusiveState() {
    impl->ClearExclusiveState();
}

bool Jit::IsExecuting() const {
    return impl->IsExecuting();
}

void Jit::DumpDisassembly() const {
    return impl->DumpDisassembly();
}

std::vector<std::string> Jit::Disassemble() const {
    return impl->Disassemble();
}

}  // namespace Dynarmic::A64
