/* This file is part of the dynarmic project.
 * Copyright (c) 2018 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#ifdef __linux__
#    include <sys/mman.h>
#endif

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mcl/scope_exit.hpp>
#include <mcl/stdint.hpp>

#include "../fuzz_util.h"
#include "../rand_int.h"
#include "../unicorn_emu/a64_unicorn.h"
#include "./testenv.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/fp/fpsr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/frontend/A64/a64_location_descriptor.h"
#include "dynarmic/frontend/A64/a64_types.h"
#include "dynarmic/frontend/A64/decoder/a64.h"
#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

// Must be declared last for all necessary operator<< to be declared prior to this.
#include <fmt/format.h>
#include <fmt/ostream.h>

using namespace Dynarmic;

static bool ShouldTestInst(u32 instruction, u64 pc, bool is_last_inst) {
    const A64::LocationDescriptor location{pc, {}};
    IR::Block block{location};
    bool should_continue = A64::TranslateSingleInstruction(block, location, instruction);
    if (!should_continue && !is_last_inst)
        return false;
    if (auto terminal = block.GetTerminal(); boost::get<IR::Term::Interpret>(&terminal))
        return false;
    for (const auto& ir_inst : block) {
        switch (ir_inst.GetOpcode()) {
        case IR::Opcode::A64ExceptionRaised:
        case IR::Opcode::A64CallSupervisor:
        case IR::Opcode::A64DataCacheOperationRaised:
        case IR::Opcode::A64GetCNTPCT:
            return false;
        default:
            continue;
        }
    }
    return true;
}

static u32 GenRandomInst(u64 pc, bool is_last_inst) {
    static const struct InstructionGeneratorInfo {
        std::vector<InstructionGenerator> generators;
        std::vector<InstructionGenerator> invalid;
    } instructions = [] {
        const std::vector<std::tuple<std::string, const char*>> list{
#define INST(fn, name, bitstring) {#fn, bitstring},
#include "dynarmic/frontend/A64/decoder/a64.inc"
#undef INST
        };

        std::vector<InstructionGenerator> generators;
        std::vector<InstructionGenerator> invalid;

        // List of instructions not to test
        const std::vector<std::string> do_not_test{
            // Unimplemented in QEMU
            "STLLR",
            // Unimplemented in QEMU
            "LDLAR",
            // Dynarmic and QEMU currently differ on how the exclusive monitor's address range works.
            "STXR",
            "STLXR",
            "STXP",
            "STLXP",
            "LDXR",
            "LDAXR",
            "LDXP",
            "LDAXP",
            // Behaviour differs from QEMU
            "MSR_reg",
            "MSR_imm",
            "MRS",
        };

        for (const auto& [fn, bitstring] : list) {
            if (fn == "UnallocatedEncoding") {
                continue;
            }
            if (std::find(do_not_test.begin(), do_not_test.end(), fn) != do_not_test.end()) {
                invalid.emplace_back(InstructionGenerator{bitstring});
                continue;
            }
            generators.emplace_back(InstructionGenerator{bitstring});
        }
        return InstructionGeneratorInfo{generators, invalid};
    }();

    while (true) {
        const size_t index = RandInt<size_t>(0, instructions.generators.size() - 1);
        const u32 inst = instructions.generators[index].Generate();

        if (std::any_of(instructions.invalid.begin(), instructions.invalid.end(), [inst](const auto& invalid) { return invalid.Match(inst); })) {
            continue;
        }
        if (ShouldTestInst(inst, pc, is_last_inst)) {
            return inst;
        }
    }
}

static u32 GenFloatInst(u64 pc, bool is_last_inst) {
    static const std::vector<InstructionGenerator> instruction_generators = [] {
        const std::vector<std::tuple<std::string, std::string, const char*>> list{
#define INST(fn, name, bitstring) {#fn, #name, bitstring},
#include "dynarmic/frontend/A64/decoder/a64.inc"
#undef INST
        };

        // List of instructions not to test
        const std::vector<std::string> do_not_test{};

        std::vector<InstructionGenerator> result;

        for (const auto& [fn, name, bitstring] : list) {
            (void)name;

            if (fn[0] != 'F') {
                continue;
            } else if (std::find(do_not_test.begin(), do_not_test.end(), fn) != do_not_test.end()) {
                continue;
            }
            result.emplace_back(InstructionGenerator{bitstring});
        }

        return result;
    }();

    while (true) {
        const size_t index = RandInt<size_t>(0, instruction_generators.size() - 1);
        const u32 instruction = instruction_generators[index].Generate();

        if (ShouldTestInst(instruction, pc, is_last_inst)) {
            return instruction;
        }
    }
}

static Dynarmic::A64::UserConfig GetUserConfig(A64TestEnv& jit_env) {
    Dynarmic::A64::UserConfig jit_user_config{&jit_env};
    jit_user_config.optimizations &= ~OptimizationFlag::FastDispatch;
    // The below corresponds to the settings for qemu's aarch64_max_initfn
    jit_user_config.dczid_el0 = 7;
    jit_user_config.ctr_el0 = 0x80038003;
    return jit_user_config;
}

static void RunTestInstance(Dynarmic::A64::Jit& jit, A64Unicorn& uni, A64TestEnv& jit_env, A64TestEnv& uni_env, const A64Unicorn::RegisterArray& regs, const A64Unicorn::VectorArray& vecs, const size_t instructions_start, const std::vector<u32>& instructions, const u32 pstate, const u32 fpcr) {
    jit_env.code_mem = instructions;
    uni_env.code_mem = instructions;
    jit_env.code_mem.emplace_back(0x14000000);  // B .
    uni_env.code_mem.emplace_back(0x14000000);  // B .
    jit_env.code_mem_start_address = instructions_start;
    uni_env.code_mem_start_address = instructions_start;
    jit_env.modified_memory.clear();
    uni_env.modified_memory.clear();
    jit_env.interrupts.clear();
    uni_env.interrupts.clear();

    const u64 initial_sp = RandInt<u64>(0x30'0000'0000, 0x40'0000'0000) * 4;

    jit.SetRegisters(regs);
    jit.SetVectors(vecs);
    jit.SetPC(instructions_start);
    jit.SetSP(initial_sp);
    jit.SetFpcr(fpcr);
    jit.SetFpsr(0);
    jit.SetPstate(pstate);
    jit.ClearCache();
    uni.SetRegisters(regs);
    uni.SetVectors(vecs);
    uni.SetPC(instructions_start);
    uni.SetSP(initial_sp);
    uni.SetFpcr(fpcr);
    uni.SetFpsr(0);
    uni.SetPstate(pstate);
    uni.ClearPageCache();

    jit_env.ticks_left = instructions.size();
    jit.Run();

    uni_env.ticks_left = instructions.size();
    uni.Run();

    SCOPE_FAIL {
        fmt::print("Instruction Listing:\n");
        for (u32 instruction : instructions) {
            fmt::print("{:08x} {}\n", instruction, Common::DisassembleAArch64(instruction));
        }
        fmt::print("\n");

        fmt::print("Initial register listing:\n");
        for (size_t i = 0; i < regs.size(); ++i) {
            fmt::print("{:3s}: {:016x}\n", A64::RegToString(static_cast<A64::Reg>(i)), regs[i]);
        }
        for (size_t i = 0; i < vecs.size(); ++i) {
            fmt::print("{:3s}: {:016x}{:016x}\n", A64::VecToString(static_cast<A64::Vec>(i)), vecs[i][1], vecs[i][0]);
        }
        fmt::print("sp : {:016x}\n", initial_sp);
        fmt::print("pc : {:016x}\n", instructions_start);
        fmt::print("p  : {:08x}\n", pstate);
        fmt::print("fpcr {:08x}\n", fpcr);
        fmt::print("fpcr.AHP   {}\n", FP::FPCR{fpcr}.AHP());
        fmt::print("fpcr.DN    {}\n", FP::FPCR{fpcr}.DN());
        fmt::print("fpcr.FZ    {}\n", FP::FPCR{fpcr}.FZ());
        fmt::print("fpcr.RMode {}\n", static_cast<size_t>(FP::FPCR{fpcr}.RMode()));
        fmt::print("fpcr.FZ16  {}\n", FP::FPCR{fpcr}.FZ16());
        fmt::print("\n");

        fmt::print("Final register listing:\n");
        fmt::print("     unicorn          dynarmic\n");
        const auto uni_regs = uni.GetRegisters();
        for (size_t i = 0; i < regs.size(); ++i) {
            fmt::print("{:3s}: {:016x} {:016x} {}\n", A64::RegToString(static_cast<A64::Reg>(i)), uni_regs[i], jit.GetRegisters()[i], uni_regs[i] != jit.GetRegisters()[i] ? "*" : "");
        }
        const auto uni_vecs = uni.GetVectors();
        for (size_t i = 0; i < vecs.size(); ++i) {
            fmt::print("{:3s}: {:016x}{:016x} {:016x}{:016x} {}\n", A64::VecToString(static_cast<A64::Vec>(i)),
                       uni_vecs[i][1], uni_vecs[i][0],
                       jit.GetVectors()[i][1], jit.GetVectors()[i][0],
                       uni_vecs[i] != jit.GetVectors()[i] ? "*" : "");
        }
        fmt::print("sp : {:016x} {:016x} {}\n", uni.GetSP(), jit.GetSP(), uni.GetSP() != jit.GetSP() ? "*" : "");
        fmt::print("pc : {:016x} {:016x} {}\n", uni.GetPC(), jit.GetPC(), uni.GetPC() != jit.GetPC() ? "*" : "");
        fmt::print("p  : {:08x} {:08x} {}\n", uni.GetPstate(), jit.GetPstate(), (uni.GetPstate() & 0xF0000000) != (jit.GetPstate() & 0xF0000000) ? "*" : "");
        fmt::print("qc : {:08x} {:08x} {}\n", uni.GetFpsr(), jit.GetFpsr(), FP::FPSR{uni.GetFpsr()}.QC() != FP::FPSR{jit.GetFpsr()}.QC() ? "*" : "");
        fmt::print("\n");

        fmt::print("Modified memory:\n");
        fmt::print("                 uni dyn\n");
        auto uni_iter = uni_env.modified_memory.begin();
        auto jit_iter = jit_env.modified_memory.begin();
        while (uni_iter != uni_env.modified_memory.end() || jit_iter != jit_env.modified_memory.end()) {
            if (uni_iter == uni_env.modified_memory.end() || (jit_iter != jit_env.modified_memory.end() && uni_iter->first > jit_iter->first)) {
                fmt::print("{:016x}:    {:02x} *\n", jit_iter->first, jit_iter->second);
                jit_iter++;
            } else if (jit_iter == jit_env.modified_memory.end() || jit_iter->first > uni_iter->first) {
                fmt::print("{:016x}: {:02x}    *\n", uni_iter->first, uni_iter->second);
                uni_iter++;
            } else if (uni_iter->first == jit_iter->first) {
                fmt::print("{:016x}: {:02x} {:02x} {}\n", uni_iter->first, uni_iter->second, jit_iter->second, uni_iter->second != jit_iter->second ? "*" : "");
                uni_iter++;
                jit_iter++;
            }
        }
        fmt::print("\n");

        const auto get_code = [&jit_env](u64 vaddr) { return jit_env.MemoryReadCode(vaddr); };
        IR::Block ir_block = A64::Translate({instructions_start, FP::FPCR{fpcr}}, get_code, {});
        Optimization::A64CallbackConfigPass(ir_block, GetUserConfig(jit_env));
        Optimization::NamingPass(ir_block);

        fmt::print("IR:\n");
        fmt::print("{}\n", IR::DumpBlock(ir_block));

        Optimization::A64GetSetElimination(ir_block);
        Optimization::DeadCodeElimination(ir_block);
        Optimization::ConstantPropagation(ir_block);
        Optimization::DeadCodeElimination(ir_block);

        fmt::print("Optimized IR:\n");
        fmt::print("{}\n", IR::DumpBlock(ir_block));

        fmt::print("x86_64:\n");
        jit.DumpDisassembly();

        fmt::print("Interrupts:\n");
        for (auto& i : uni_env.interrupts) {
            puts(i.c_str());
        }
    };

    REQUIRE(uni_env.code_mem_modified_by_guest == jit_env.code_mem_modified_by_guest);
    if (uni_env.code_mem_modified_by_guest) {
        return;
    }

    REQUIRE(uni.GetPC() == jit.GetPC());
    REQUIRE(uni.GetRegisters() == jit.GetRegisters());
    REQUIRE(uni.GetVectors() == jit.GetVectors());
    REQUIRE(uni.GetSP() == jit.GetSP());
    REQUIRE((uni.GetPstate() & 0xF0000000) == (jit.GetPstate() & 0xF0000000));
    REQUIRE(uni_env.modified_memory == jit_env.modified_memory);
    REQUIRE(uni_env.interrupts.empty());
    REQUIRE(FP::FPSR{uni.GetFpsr()}.QC() == FP::FPSR{jit.GetFpsr()}.QC());
}

TEST_CASE("A64: Single random instruction", "[a64]") {
    A64TestEnv jit_env{};
    A64TestEnv uni_env{};

    Dynarmic::A64::Jit jit{GetUserConfig(jit_env)};
    A64Unicorn uni{uni_env};

    A64Unicorn::RegisterArray regs;
    A64Unicorn::VectorArray vecs;
    std::vector<u32> instructions(1);

    for (size_t iteration = 0; iteration < 100000; ++iteration) {
        std::generate(regs.begin(), regs.end(), [] { return RandInt<u64>(0, ~u64(0)); });
        std::generate(vecs.begin(), vecs.end(), RandomVector);

        instructions[0] = GenRandomInst(0, true);

        const u64 start_address = RandInt<u64>(0, 0x10'0000'0000) * 4;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const u32 fpcr = RandomFpcr();

        INFO("Instruction: 0x" << std::hex << instructions[0]);

        RunTestInstance(jit, uni, jit_env, uni_env, regs, vecs, start_address, instructions, pstate, fpcr);
    }
}

TEST_CASE("A64: Floating point instructions", "[a64]") {
    A64TestEnv jit_env{};
    A64TestEnv uni_env{};

    Dynarmic::A64::Jit jit{GetUserConfig(jit_env)};
    A64Unicorn uni{uni_env};

    static constexpr std::array<u64, 80> float_numbers{
        0x00000000,  // positive zero
        0x00000001,  // smallest positive denormal
        0x00000076,  //
        0x00002b94,  //
        0x00636d24,  //
        0x007fffff,  // largest positive denormal
        0x00800000,  // smallest positive normalised real
        0x00800002,  //
        0x01398437,  //
        0x0ba98d27,  //
        0x0ba98d7a,  //
        0x751f853a,  //
        0x7f7ffff0,  //
        0x7f7fffff,  // largest positive normalised real
        0x7f800000,  // positive infinity
        0x7f800001,  // first positive SNaN
        0x7f984a37,  //
        0x7fbfffff,  // last positive SNaN
        0x7fc00000,  // first positive QNaN
        0x7fd9ba98,  //
        0x7fffffff,  // last positive QNaN
        0x80000000,  // negative zero
        0x80000001,  // smallest negative denormal
        0x80000076,  //
        0x80002b94,  //
        0x80636d24,  //
        0x807fffff,  // largest negative denormal
        0x80800000,  // smallest negative normalised real
        0x80800002,  //
        0x81398437,  //
        0x8ba98d27,  //
        0x8ba98d7a,  //
        0xf51f853a,  //
        0xff7ffff0,  //
        0xff7fffff,  // largest negative normalised real
        0xff800000,  // negative infinity
        0xff800001,  // first negative SNaN
        0xff984a37,  //
        0xffbfffff,  // last negative SNaN
        0xffc00000,  // first negative QNaN
        0xffd9ba98,  //
        0xffffffff,  // last negative QNaN
        // some random numbers follow
        0x4f3495cb,
        0xe73a5134,
        0x7c994e9e,
        0x6164bd6c,
        0x09503366,
        0xbf5a97c9,
        0xe6ff1a14,
        0x77f31e2f,
        0xaab4d7d8,
        0x0966320b,
        0xb26bddee,
        0xb5c8e5d3,
        0x317285d3,
        0x3c9623b1,
        0x51fd2c7c,
        0x7b906a6c,
        0x3f800000,
        0x3dcccccd,
        0x3f000000,
        0x42280000,
        0x3eaaaaab,
        0xc1200000,
        0xbf800000,
        0xbf8147ae,
        0x3f8147ae,
        0x415df525,
        0xc79b271e,
        0x460e8c84,
        // some 64-bit-float upper-halves
        0x7ff00000,  // +SNaN / +Inf
        0x7ff0abcd,  // +SNaN
        0x7ff80000,  // +QNaN
        0x7ff81234,  // +QNaN
        0xfff00000,  // -SNaN / -Inf
        0xfff05678,  // -SNaN
        0xfff80000,  // -QNaN
        0xfff809ef,  // -QNaN
        0x3ff00000,  // Number near +1.0
        0xbff00000,  // Number near -1.0
    };

    const auto gen_float = [&] {
        if (RandInt<size_t>(0, 1) == 0) {
            return RandInt<u64>(0, 0xffffffff);
        }
        return float_numbers[RandInt<size_t>(0, float_numbers.size() - 1)];
    };

    const auto gen_vector = [&] {
        u64 upper = (gen_float() << 32) | gen_float();
        u64 lower = (gen_float() << 32) | gen_float();
        return Vector{lower, upper};
    };

    A64Unicorn::RegisterArray regs;
    A64Unicorn::VectorArray vecs;
    std::vector<u32> instructions(1);

    for (size_t iteration = 0; iteration < 100000; ++iteration) {
        std::generate(regs.begin(), regs.end(), gen_float);
        std::generate(vecs.begin(), vecs.end(), gen_vector);

        instructions[0] = GenFloatInst(0, true);

        const u64 start_address = RandInt<u64>(0, 0x10'0000'0000) * 4;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const u32 fpcr = RandomFpcr();

        INFO("Instruction: 0x" << std::hex << instructions[0]);

        RunTestInstance(jit, uni, jit_env, uni_env, regs, vecs, start_address, instructions, pstate, fpcr);
    }
}

TEST_CASE("A64: Small random block", "[a64]") {
    A64TestEnv jit_env{};
    A64TestEnv uni_env{};

    Dynarmic::A64::Jit jit{GetUserConfig(jit_env)};
    A64Unicorn uni{uni_env};

    A64Unicorn::RegisterArray regs;
    A64Unicorn::VectorArray vecs;
    std::vector<u32> instructions(5);

    for (size_t iteration = 0; iteration < 100000; ++iteration) {
        std::generate(regs.begin(), regs.end(), [] { return RandInt<u64>(0, ~u64(0)); });
        std::generate(vecs.begin(), vecs.end(), RandomVector);

        instructions[0] = GenRandomInst(0, false);
        instructions[1] = GenRandomInst(4, false);
        instructions[2] = GenRandomInst(8, false);
        instructions[3] = GenRandomInst(12, false);
        instructions[4] = GenRandomInst(16, true);

        const u64 start_address = RandInt<u64>(0, 0x10'0000'0000) * 4;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const u32 fpcr = RandomFpcr();

        INFO("Instruction 1: 0x" << std::hex << instructions[0]);
        INFO("Instruction 2: 0x" << std::hex << instructions[1]);
        INFO("Instruction 3: 0x" << std::hex << instructions[2]);
        INFO("Instruction 4: 0x" << std::hex << instructions[3]);
        INFO("Instruction 5: 0x" << std::hex << instructions[4]);

        RunTestInstance(jit, uni, jit_env, uni_env, regs, vecs, start_address, instructions, pstate, fpcr);
    }
}

TEST_CASE("A64: Large random block", "[a64]") {
    A64TestEnv jit_env{};
    A64TestEnv uni_env{};

    Dynarmic::A64::Jit jit{GetUserConfig(jit_env)};
    A64Unicorn uni{uni_env};

    A64Unicorn::RegisterArray regs;
    A64Unicorn::VectorArray vecs;

    constexpr size_t instruction_count = 100;
    std::vector<u32> instructions(instruction_count);

    for (size_t iteration = 0; iteration < 500; ++iteration) {
        std::generate(regs.begin(), regs.end(), [] { return RandInt<u64>(0, ~u64(0)); });
        std::generate(vecs.begin(), vecs.end(), RandomVector);

        for (size_t j = 0; j < instruction_count; ++j) {
            instructions[j] = GenRandomInst(j * 4, j == instruction_count - 1);
        }

        const u64 start_address = RandInt<u64>(0, 0x10'0000'0000) * 4;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const u32 fpcr = RandomFpcr();

        RunTestInstance(jit, uni, jit_env, uni_env, regs, vecs, start_address, instructions, pstate, fpcr);
    }
}

namespace {

/// Ends the run at a supervisor call, as a user without cycle counting does.
class UncountedTestEnv final : public A64TestEnv {
public:
    void CallSVC(u32) override { jit->HaltExecution(); }

    A64::Jit* jit = nullptr;
};

u32 RandomCompare() {
    static constexpr std::array<u32, 7> of_registers{
        0x2B000000,  // ADDS
        0x6B000000,  // SUBS
        0x6A000000,  // ANDS
        0x3A000000,  // ADCS
        0x7A000000,  // SBCS
        0x31000000,  // ADDS (immediate)
        0x71000000,  // SUBS (immediate)
    };
    const u32 rd = RandInt<u32>(0, 1) == 0 ? 31 : RandInt<u32>(0, 7);
    const u32 operand = RandInt<u32>(0, 7) << 16;  // Of an immediate, some of its bits.
    return of_registers[RandInt<size_t>(0, of_registers.size() - 1)] | RandInt<u32>(0, 1) << 31 | operand | RandInt<u32>(0, 7) << 5 | rd;
}

u32 RandomConditional() {
    static constexpr std::array<u32, 6> all{
        0x1A800000,  // CSEL
        0x1A800400,  // CSINC
        0x5A800000,  // CSINV
        0x5A800400,  // CSNEG
        0x7A400000,  // CCMP
        0x3A400000,  // CCMN
    };
    return all[RandInt<size_t>(0, all.size() - 1)] | RandInt<u32>(0, 1) << 31 | RandInt<u32>(0, 7) << 16 | RandInt<u32>(0, 15) << 12 | RandInt<u32>(0, 7) << 5 | RandInt<u32>(0, 7);
}

/// A jump over up to `furthest` instructions.
u32 RandomForwardJump(size_t furthest) {
    const u32 distance = RandInt<u32>(1, static_cast<u32>(std::min<size_t>(furthest, 12)));
    switch (RandInt<u32>(0, 5)) {
    case 0:
        return 0x14000000 | distance;  // B
    case 1:
        return 0x34000000 | RandInt<u32>(0, 1) << 31 | RandInt<u32>(0, 1) << 24 | distance << 5 | RandInt<u32>(0, 7);  // CBZ, CBNZ
    case 2:
        return 0x36000000 | RandInt<u32>(0, 1) << 24 | RandInt<u32>(0, 31) << 19 | distance << 5 | RandInt<u32>(0, 7);  // TBZ, TBNZ
    default:
        return 0x54000000 | distance << 5 | RandInt<u32>(0, 15);  // B.cond
    }
}

}  // namespace

TEST_CASE("A64: Random forward jumps without cycle counting", "[a64]") {
    UncountedTestEnv jit_env;
    A64TestEnv uni_env;
    A64::UserConfig conf = GetUserConfig(jit_env);
    conf.enable_cycle_counting = false;
    A64::Jit jit{conf};
    jit_env.jit = &jit;
    A64Unicorn uni{uni_env};

    constexpr size_t instruction_count = 60;
    for (size_t iteration = 0; iteration < 20000; ++iteration) {
        A64Unicorn::RegisterArray regs;
        A64Unicorn::VectorArray vecs;
        std::generate(regs.begin(), regs.end(), [] { return RandInt<u64>(0, ~u64(0)); });
        std::generate(vecs.begin(), vecs.end(), RandomVector);
        // Some are equal, some are near zero, so that each condition is met at times.
        for (size_t i = 0; i < 4; ++i) {
            regs[RandInt<size_t>(0, 7)] = RandInt<u32>(0, 1) == 0 ? regs[RandInt<size_t>(0, 7)] : RandInt<u64>(0, 2) - 1;
        }

        std::vector<u32> instructions;
        while (instructions.size() < instruction_count) {
            const u32 kind = RandInt<u32>(0, 99);
            if (kind < 35) {
                instructions.push_back(GenRandomInst(instructions.size() * 4, false));
            } else if (kind < 60) {
                instructions.push_back(RandomCompare());
            } else if (kind < 80) {
                instructions.push_back(RandomConditional());
            } else {
                instructions.push_back(RandomForwardJump(instruction_count - instructions.size()));
            }
        }

        const u64 start = RandInt<u64>(0, 0x10'0000'0000) * 4;
        const u64 sp = RandInt<u64>(0x30'0000'0000, 0x40'0000'0000) * 4;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const u32 fpcr = RandomFpcr();

        const auto prepare = [&](A64TestEnv& env, auto& processor, u32 last) {
            env.code_mem = instructions;
            env.code_mem.push_back(last);
            env.code_mem_start_address = start;
            env.code_mem_modified_by_guest = false;
            env.modified_memory.clear();
            env.interrupts.clear();
            env.ticks_left = instruction_count + 1;
            processor.SetRegisters(regs);
            processor.SetVectors(vecs);
            processor.SetPC(start);
            processor.SetSP(sp);
            processor.SetFpcr(fpcr);
            processor.SetFpsr(0);
            processor.SetPstate(pstate);
        };
        prepare(jit_env, jit, 0xD4000001);  // SVC 0
        prepare(uni_env, uni, 0x14000000);  // B .
        jit.ClearCache();
        uni.ClearPageCache();
        jit.Run();
        uni.Run();
        if (uni_env.code_mem_modified_by_guest || jit_env.code_mem_modified_by_guest) {
            continue;
        }

        SCOPE_FAIL {
            for (const u32 instruction : instructions) {
                fmt::print("{:08x} {}\n", instruction, Common::DisassembleAArch64(instruction));
            }
            for (size_t i = 0; i < regs.size(); ++i) {
                fmt::print("x{:<2}: {:016x} -> {:016x}, not {:016x}\n", i, regs[i], uni.GetRegisters()[i], jit.GetRegisters()[i]);
            }
            fmt::print("pstate {:08x}, fpcr {:08x}\n", pstate, fpcr);
        };
        REQUIRE(uni_env.interrupts.empty());
        REQUIRE(uni.GetPC() == start + instruction_count * 4);
        REQUIRE(jit.GetPC() == uni.GetPC() + 4);
        REQUIRE(uni.GetRegisters() == jit.GetRegisters());
        REQUIRE(uni.GetVectors() == jit.GetVectors());
        REQUIRE(uni.GetSP() == jit.GetSP());
        REQUIRE((uni.GetPstate() & 0xF0000000) == (jit.GetPstate() & 0xF0000000));
        REQUIRE(uni_env.modified_memory == jit_env.modified_memory);
    }
}

#ifdef __linux__

namespace {

/// Real memory at an address, with a second half that only callbacks can reach.
class HalfHiddenMemory {
public:
    static constexpr u64 address = 0x10'0000'0000;
    static constexpr size_t half = 0x10000;

    HalfHiddenMemory() {
        REQUIRE(mmap(Start(), 2 * half, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0) == Start());
        REQUIRE(mprotect(Start(), half, PROT_READ | PROT_WRITE) == 0);
    }
    ~HalfHiddenMemory() { munmap(Start(), 2 * half); }
    HalfHiddenMemory(const HalfHiddenMemory&) = delete;
    HalfHiddenMemory& operator=(const HalfHiddenMemory&) = delete;

    static u8* Start() { return reinterpret_cast<u8*>(address); }
};

/// Has `contents` where `HalfHiddenMemory` is.
class HalfHiddenEnv final : public A64TestEnv {
public:
    std::uint8_t MemoryRead8(u64 vaddr) override {
        const u64 offset = vaddr - HalfHiddenMemory::address;
        return offset < contents.size() ? contents[offset] : A64TestEnv::MemoryRead8(vaddr);
    }
    void MemoryWrite8(u64 vaddr, std::uint8_t value) override { contents.at(vaddr - HalfHiddenMemory::address) = value; }
    void CallSVC(u32) override { jit->HaltExecution(); }

    std::vector<u8> contents = std::vector<u8>(2 * HalfHiddenMemory::half);
    A64::Jit* jit = nullptr;
};

/// X8 to X11 are addresses, X12 and X13 are small.
u32 RandomAccess() {
    const u32 base = RandInt<u32>(8, 11) << 5;
    const u32 value = RandInt<u32>(0, 7);
    const u32 size = RandInt<u32>(0, 3) << 30;
    const u32 load = RandInt<u32>(0, 1) << 22;
    const u32 is_vector = RandInt<u32>(0, 1) << 26;
    switch (RandInt<u32>(0, 4)) {
    case 4:
        return 0x39000000 | size | RandInt<u32>(0, 500) << 10 | base | base >> 5;  // The address itself
    case 0:
        return 0x39000000 | size | is_vector | load | RandInt<u32>(0, 500) << 10 | base | value;  // Offset
    case 1: {
        static constexpr std::array<u32, 3> modes{0x000, 0x400, 0xC00};  // LDUR, after, before
        return 0x38000000 | size | is_vector | load | RandInt<u32>(0, 511) << 12 | modes[RandInt<size_t>(0, 2)] | base | value;
    }
    case 2:
        return 0x38206800 | size | is_vector | load | RandInt<u32>(12, 13) << 16 | RandInt<u32>(0, 1) << 12 | base | value;  // Register
    default: {
        const u32 mode = RandInt<u32>(1, 3) << 23;
        const u32 second = load ? (value + 1) % 8 : RandInt<u32>(0, 7);
        return 0x28000000 | RandInt<u32>(0, 1) << 31 | mode | load | RandInt<u32>(0, 127) << 15 | second << 10 | base | value;  // Pair
    }
    }
}

/// Sums, some with a shifted operand, and what often lies between them.
u32 RandomSum() {
    const u32 is_long = RandInt<u32>(0, 1) << 31;
    const u32 is_subtraction = RandInt<u32>(0, 1) << 30;
    const u32 registers = RandInt<u32>(0, 7) << 5 | RandInt<u32>(0, 7);
    switch (RandInt<u32>(0, 3)) {
    case 0:
        return 0x0B000000 | is_long | is_subtraction | RandInt<u32>(0, 7) << 16 | RandInt<u32>(0, 4) << 10 | registers;
    case 1:
        return 0x11000000 | is_long | is_subtraction | RandInt<u32>(0, 4095) << 10 | registers;
    case 2:
        return 0x53001C00 | registers;  // UXTB
    default:
        return 0x0A000000 | is_long | RandInt<u32>(0, 2) << 29 | RandInt<u32>(0, 7) << 16 | registers;  // AND, ORR, EOR
    }
}

/// Floating-point numbers in the lowest part of a vector register, whose rest is seldom zero.
u32 RandomScalar() {
    const u32 is_double = RandInt<u32>(0, 1) << 22;
    const u32 registers = RandInt<u32>(0, 7) << 5 | RandInt<u32>(0, 7);
    const u32 second = RandInt<u32>(0, 7) << 16;
    static constexpr std::array<u32, 6> two_operands{0x1E202800, 0x1E203800, 0x1E200800, 0x1E208800, 0x1E204800, 0x1E205800};
    static constexpr std::array<u32, 3> one_operand{0x1E204000, 0x1E20C000, 0x1E214000};
    // Between general and vector registers, between the two sizes, and to every part of a vector.
    static constexpr std::array<u32, 9> moves{0x1E260000, 0x1E270000, 0x9E660000, 0x9E670000, 0x1E22C000, 0x1E624000, 0x1E220000, 0x4E040400, 0x4E080400};
    switch (RandInt<u32>(0, 5)) {
    case 0:
        return 0x1E202000 | is_double | second | (registers & 0x3E0);  // FCMP
    case 1:
        return 0x1E200C00 | is_double | second | RandInt<u32>(0, 13) << 12 | registers;  // FCSEL
    case 2:
        return one_operand[RandInt<size_t>(0, one_operand.size() - 1)] | is_double | registers;
    case 3:
        return moves[RandInt<size_t>(0, moves.size() - 1)] | registers;
    default:
        return two_operands[RandInt<size_t>(0, two_operands.size() - 1)] | is_double | second | registers;
    }
}

}  // namespace

// Hidden: Catch takes the signal handler back at the start of every test, so this one has to run alone.
TEST_CASE("A64: Random jumps and memory accesses without callbacks", "[.a64faults]") {
    HalfHiddenMemory memory;
    HalfHiddenEnv jit_env;
    HalfHiddenEnv uni_env;
    A64::UserConfig conf{&jit_env};
    conf.enable_cycle_counting = false;
    conf.fastmem_pointer = 0;
    conf.fastmem_address_space_bits = 64;
    conf.recompile_on_fastmem_failure = false;
    A64::Jit jit{conf};
    jit_env.jit = &jit;
    A64Unicorn uni{uni_env};

    constexpr size_t instruction_count = 60;
    for (size_t iteration = 0; iteration < 20000; ++iteration) {
        A64Unicorn::RegisterArray regs;
        A64Unicorn::VectorArray vecs;
        std::generate(regs.begin(), regs.end(), [] { return RandInt<u64>(0, ~u64(0)); });
        std::generate(vecs.begin(), vecs.end(), RandomVector);
        for (size_t i = 0; i < 4; ++i) {
            regs[RandInt<size_t>(0, 7)] = RandInt<u32>(0, 1) == 0 ? regs[RandInt<size_t>(0, 7)] : RandInt<u64>(0, 2) - 1;
        }
        const bool is_hidden_used = iteration % 8 == 0;
        for (size_t i = 8; i < 12; ++i) {
            const u64 part = is_hidden_used && RandInt<u32>(0, 1) == 0 ? HalfHiddenMemory::half : 0;
            regs[i] = HalfHiddenMemory::address + part + 0x7000 + RandInt<u64>(0, 0x1000);
        }
        regs[12] = RandInt<u64>(0, 0x100);
        regs[13] = RandInt<u64>(0, 0x100) - 0x80;

        std::vector<u32> instructions;
        while (instructions.size() < instruction_count) {
            const u32 kind = RandInt<u32>(0, 99);
            if (kind < 30) {
                instructions.push_back(RandomAccess());
            } else if (kind < 45) {
                instructions.push_back(RandomScalar());
            } else if (kind < 57) {
                instructions.push_back(RandomSum());
            } else if (kind < 70) {
                instructions.push_back(RandomCompare());
            } else if (kind < 80) {
                instructions.push_back(RandomConditional());
            } else {
                instructions.push_back(RandomForwardJump(instruction_count - instructions.size()));
            }
        }

        for (size_t i = 0; i < 0x200; ++i) {
            // Zeros are common, so that the tests for zero are met.
            uni_env.contents[RandInt<size_t>(0, uni_env.contents.size() - 1)] = static_cast<u8>(RandInt<u32>(0, 0xFF));
        }
        jit_env.contents = uni_env.contents;
        std::copy_n(uni_env.contents.data(), HalfHiddenMemory::half, HalfHiddenMemory::Start());

        const u64 start = 0x8000;
        const u32 pstate = RandInt<u32>(0, 0xF) << 28;
        const auto prepare = [&](A64TestEnv& env, auto& processor, u32 last) {
            env.code_mem = instructions;
            env.code_mem.push_back(last);
            env.code_mem_start_address = start;
            env.interrupts.clear();
            env.ticks_left = instruction_count + 1;
            processor.SetRegisters(regs);
            processor.SetVectors(vecs);
            processor.SetPC(start);
            processor.SetSP(HalfHiddenMemory::address);
            processor.SetPstate(pstate);
        };
        prepare(jit_env, jit, 0xD4000001);  // SVC 0
        prepare(uni_env, uni, 0x14000000);  // B .
        jit.ClearCache();
        uni.ClearPageCache();
        jit.Run();
        uni.Run();
        std::copy_n(HalfHiddenMemory::Start(), HalfHiddenMemory::half, jit_env.contents.data());

        SCOPE_FAIL {
            for (const u32 instruction : instructions) {
                fmt::print("{:08x} {}\n", instruction, Common::DisassembleAArch64(instruction));
            }
            for (size_t i = 0; i < regs.size(); ++i) {
                fmt::print("x{:<2}: {:016x} -> {:016x}, not {:016x}\n", i, regs[i], uni.GetRegisters()[i], jit.GetRegisters()[i]);
            }
            fmt::print("pstate {:08x} -> {:08x}, not {:08x}\n", pstate, uni.GetPstate(), jit.GetPstate());
            jit.DumpDisassembly();
        };
        REQUIRE(uni_env.interrupts.empty());
        REQUIRE(uni.GetPC() == start + instruction_count * 4);
        REQUIRE(jit.GetPC() == uni.GetPC() + 4);
        REQUIRE(uni.GetRegisters() == jit.GetRegisters());
        REQUIRE(uni.GetVectors() == jit.GetVectors());
        REQUIRE((uni.GetPstate() & 0xF0000000) == (jit.GetPstate() & 0xF0000000));
        REQUIRE(uni_env.contents == jit_env.contents);
    }
}

#endif
