/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "./testenv.h"
#include "dynarmic/interface/A64/a64.h"

using namespace Dynarmic;

namespace {

constexpr size_t processor_count = 4;

/// Adds the numbers from X1 down to 1 with a call for each, then stays at address 36.
std::vector<u32> SumWithCalls() {
    return {
        0xd2800000,  //  0: MOV X0, 0
        0x94000009,  //  4: BL 40
        0xf1000421,  //  8: SUBS X1, X1, 1
        0x54ffffc1,  // 12: B.NE 4
        0xd2800902,  // 16: MOV X2, 72
        0xd63f0040,  // 20: BLR X2
        0x14000003,  // 24: B 36
        0xd503201f,  // 28: NOP
        0xd503201f,  // 32: NOP
        0x14000000,  // 36: B .
        0x8b010000,  // 40: ADD X0, X0, X1
        0xd65f03c0,  // 44: RET
        0xd503201f,  // 48: NOP
        0xd503201f,  // 52: NOP
        0xd503201f,  // 56: NOP
        0xd503201f,  // 60: NOP
        0xd503201f,  // 64: NOP
        0xd503201f,  // 68: NOP
        0x91000400,  // 72: ADD X0, X0, 1
        0xd65f03c0,  // 76: RET
    };
}

struct Processor {
    Processor(std::vector<u32> code, size_t id, u64& thread_pointer)
            : thread_pointer(thread_pointer) {
        env.code_mem = std::move(code);
        conf.callbacks = &env;
        conf.processor_id = id;
        conf.tpidr_el0 = &thread_pointer;
    }

    void Run(u64 pc, u64 ticks) {
        jit->SetPC(pc);
        env.ticks_left = ticks;
        while (env.ticks_left != 0) {
            jit->Run();
        }
    }

    A64TestEnv env;
    A64::UserConfig conf;
    std::unique_ptr<A64::Jit> jit;
    u64& thread_pointer;
};

struct Machine {
    explicit Machine(const std::vector<u32>& code, size_t code_cache_size = 64 * 1024 * 1024)
            : reader(code, 0, thread_pointers[0]) {
        reader.conf.code_cache_size = code_cache_size;
        translations = std::make_shared<A64::Translations>(reader.conf);
        for (size_t id = 0; id < processor_count; id++) {
            auto& processor = processors.emplace_back(std::make_unique<Processor>(code, id, thread_pointers[id]));
            processor->conf.code_cache_size = code_cache_size;
            processor->jit = std::make_unique<A64::Jit>(processor->conf, translations);
        }
    }

    std::array<u64, processor_count> thread_pointers{};
    Processor reader;
    std::shared_ptr<A64::Translations> translations;
    std::vector<std::unique_ptr<Processor>> processors;
};

template<typename Body>
void OnThreads(Machine& machine, Body body) {
    std::vector<std::thread> threads;
    for (auto& processor : machine.processors) {
        threads.emplace_back([&body, &processor] { body(*processor); });
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

}  // namespace

TEST_CASE("processors that share translations compute apart", "[a64][shared]") {
    Machine machine{SumWithCalls()};
    std::atomic<int> wrong = 0;

    OnThreads(machine, [&](Processor& processor) {
        for (u64 count = 1; count <= 300; count++) {
            const u64 start = count + processor.conf.processor_id * 1000;
            processor.jit->SetRegister(1, start);
            processor.Run(0, start * 5 + 20);
            wrong += processor.jit->GetRegister(0) != start * (start + 1) / 2 + 1;
        }
    });

    REQUIRE(wrong == 0);
}

TEST_CASE("a processor's own memory and thread pointer are used by shared code", "[a64][shared]") {
    Machine machine{{
        0xd53bd040,  // MRS X0, TPIDR_EL0
        0xf9400001,  // LDR X1, [X0]
        0xf9000401,  // STR X1, [X0, 8]
        0x14000000,  // B .
    }};
    for (size_t id = 0; id < processor_count; id++) {
        machine.thread_pointers[id] = 0x1000 * (id + 1);
        machine.processors[id]->env.MemoryWrite64(0x1000 * (id + 1), 7 + id);
    }

    for (size_t id = 0; id < processor_count; id++) {
        Processor& processor = *machine.processors[id];
        processor.Run(0, 5);
        REQUIRE(processor.jit->GetRegister(0) == 0x1000 * (id + 1));
        REQUIRE(processor.env.MemoryRead64(0x1000 * (id + 1) + 8) == 7 + id);
    }
}

TEST_CASE("code translated ahead is the code that runs", "[a64][shared]") {
    Machine machine{SumWithCalls()};
    machine.translations->Translate(machine.processors[0]->jit->GetPC());
    const size_t size = machine.translations->CodeSize();
    REQUIRE(size != 0);
    machine.translations->Translate(machine.processors[0]->jit->GetPC());
    REQUIRE(machine.translations->CodeSize() == size);

    machine.processors[0]->jit->SetRegister(1, 10);
    machine.processors[0]->Run(0, 100);
    REQUIRE(machine.processors[0]->jit->GetRegister(0) == 56);
}

TEST_CASE("changed code reaches every processor", "[a64][shared]") {
    Machine machine{SumWithCalls()};
    for (u32 step = 1; step <= 20; step++) {
        machine.reader.env.code_mem[18] = 0x91000000 | step << 10;  // ADD X0, X0, step
        for (auto& processor : machine.processors) {
            processor->env.code_mem = machine.reader.env.code_mem;
        }
        machine.translations->InvalidateCacheRange(72, 4);
        for (auto& processor : machine.processors) {
            processor->jit->SetRegister(1, 10);
            processor->Run(0, 100);
            REQUIRE(processor->jit->GetRegister(0) == 55 + step);
        }
    }
}

TEST_CASE("code is forgotten and cleared while processors run it", "[a64][shared]") {
    Machine machine{SumWithCalls()};
    std::atomic<int> wrong = 0;
    std::atomic<bool> is_done = false;

    std::thread changer{[&] {
        for (u32 round = 0; !is_done; round++) {
            machine.translations->InvalidateCacheRange(round % 3 * 32, 16);
            machine.translations->Translate(4);
            if (round % 4 == 0) {
                machine.processors[round / 4 % processor_count]->jit->ClearCache();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
    }};
    OnThreads(machine, [&](Processor& processor) {
        for (u64 round = 0; round < 20000; round++) {
            const u64 start = 1000 + round % 1000;
            processor.jit->SetRegister(1, start);
            processor.Run(0, start * 5 + 20);
            wrong += processor.jit->GetRegister(0) != start * (start + 1) / 2 + 1;
        }
    });
    is_done = true;
    changer.join();

    REQUIRE(wrong == 0);
}

TEST_CASE("a full code cache starts over", "[a64][shared]") {
    // One block for each address: 200,000 of them do not fit in 40 MB.
    std::vector<u32> code(400'000, 0x91000400);  // ADD X0, X0, 1
    for (size_t i = 1; i < code.size(); i += 2) {
        code[i] = 0x14000001;  // B to the next
    }
    code.back() = 0x14000000;  // B .
    Machine machine{code, 40 * 1024 * 1024};
    std::atomic<int> wrong = 0;

    OnThreads(machine, [&](Processor& processor) {
        for (int round = 0; round < 3; round++) {
            processor.jit->SetRegister(0, 0);
            processor.Run(0, code.size() + 10);
            wrong += processor.jit->GetRegister(0) != code.size() / 2;
        }
    });

    REQUIRE(wrong == 0);
}
