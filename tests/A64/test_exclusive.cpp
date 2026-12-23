/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <array>
#include <functional>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <oaknut/oaknut.hpp>

#include "./testenv.h"
#include "dynarmic/frontend/A64/translate/exclusive_analysis.h"
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"

using namespace Dynarmic;
using namespace oaknut::util;

namespace {

constexpr size_t core_count = 4;
constexpr u64 rounds = 200'000;

using Assemble = std::function<void(oaknut::VectorCodeGenerator&)>;

class Env final : public A64TestEnv {
public:
    explicit Env(const Assemble& assemble) {
        oaknut::VectorCodeGenerator code{code_mem, nullptr};
        assemble(code);
    }
    void CallSVC(u32) override { jit->HaltExecution(); }
    u64 GetTicksRemaining() override { return 1; }

    A64::Jit* jit = nullptr;
};

/// Runs the program on every core at once: X0 = memory, X1 = rounds.
void RunOnAllCores(const Assemble& assemble, void* memory) {
    ExclusiveMonitor monitor{core_count};
    std::vector<std::thread> threads;
    for (size_t core = 0; core < core_count; ++core) {
        threads.emplace_back([&, core] {
            Env env{assemble};
            A64::UserConfig conf{&env};
            conf.processor_id = core;
            conf.global_monitor = &monitor;
            conf.fastmem_pointer = 0;
            conf.fastmem_address_space_bits = 64;
            conf.fastmem_exclusive_access = true;
            conf.enable_cycle_counting = false;
            A64::Jit jit{conf};
            env.jit = &jit;
            jit.SetPC(0);
            jit.SetRegister(0, reinterpret_cast<u64>(memory));
            jit.SetRegister(1, rounds);
            jit.Run();
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

bool IsByValue(const Assemble& assemble) {
    std::vector<u32> words;
    oaknut::VectorCodeGenerator code{words, nullptr};
    assemble(code);
    size_t read = 0;
    while (!A64::IsExclusiveRead(words.at(read))) {
        ++read;
    }
    return A64::IsExclusiveByValue(read * 4, [&](u64 vaddr) -> std::optional<u32> {
        return vaddr / 4 < words.size() ? std::optional{words[vaddr / 4]} : std::nullopt;
    });
}

void AssembleCounter(oaknut::VectorCodeGenerator& code) {
    oaknut::Label again;
    code.l(again);
    code.LDAXR(W2, X0);
    code.ADD(W2, W2, 1);
    code.STLXR(W3, W2, X0);
    code.CBNZ(W3, again);
    code.SUBS(X1, X1, 1);
    code.B(NE, again);
    code.SVC(0);
}

void AssembleLock(oaknut::VectorCodeGenerator& code) {
    oaknut::Label lock, unlock;
    code.MOV(W4, 1);
    code.l(lock);
    code.LDAXR(W2, X0);
    code.STLXR(W3, W4, X0);
    code.CBNZ(W3, lock);
    code.CBNZ(W2, lock);
    code.LDR(X5, X0, 8);
    code.ADD(X5, X5, 1);
    code.STR(X5, X0, 8);
    code.l(unlock);
    code.LDAXR(WZR, X0);
    code.STLXR(W3, WZR, X0);
    code.CBNZ(W3, unlock);
    code.SUBS(X1, X1, 1);
    code.B(NE, lock);
    code.SVC(0);
}

/// Takes the first node of a list and puts it back. Between the read and the write, the taking reads the node.
void AssembleList(oaknut::VectorCodeGenerator& code) {
    oaknut::Label take, put;
    code.l(take);
    code.LDAXR(X2, X0);
    code.CBZ(X2, take);
    code.LDR(X3, X2);
    code.STLXR(W4, X3, X0);
    code.CBNZ(W4, take);
    code.l(put);
    code.LDR(X5, X0);
    code.STR(X5, X2);
    code.LDAXR(X6, X0);
    code.CMP(X6, X5);
    code.B(NE, put);
    code.STLXR(W4, X2, X0);
    code.CBNZ(W4, put);
    code.SUBS(X1, X1, 1);
    code.B(NE, take);
    code.SVC(0);
}

}  // namespace

TEST_CASE("A64: exclusive reads that can do without the monitor", "[a64]") {
    REQUIRE(IsByValue(AssembleCounter));
    REQUIRE(IsByValue(AssembleLock));
    REQUIRE_FALSE(IsByValue(AssembleList));
}

TEST_CASE("A64: exclusive counter on several cores", "[a64]") {
    alignas(16) u64 counter = 0;
    RunOnAllCores(AssembleCounter, &counter);
    REQUIRE(counter == core_count * rounds);
}

TEST_CASE("A64: exclusive lock on several cores", "[a64]") {
    alignas(16) std::array<u64, 2> memory{};
    RunOnAllCores(AssembleLock, memory.data());
    REQUIRE(memory[0] == 0);
    REQUIRE(memory[1] == core_count * rounds);
}

TEST_CASE("A64: exclusive list on several cores", "[a64]") {
    struct alignas(64) Node {
        Node* next = nullptr;
    };
    std::array<Node, core_count + 2> nodes;
    for (size_t i = 0; i + 1 < nodes.size(); ++i) {
        nodes[i].next = &nodes[i + 1];
    }
    alignas(16) Node* first = nodes.data();
    RunOnAllCores(AssembleList, &first);

    size_t count = 0;
    for (const Node* node = first; node != nullptr && count <= nodes.size(); node = node->next) {
        ++count;
    }
    REQUIRE(count == nodes.size());
}
