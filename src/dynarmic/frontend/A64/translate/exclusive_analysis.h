/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

#include "dynarmic/frontend/A64/translate/a64_translate.h"

namespace Dynarmic::A64 {

/// LDXR, LDAXR, LDXP and LDAXP.
bool IsExclusiveRead(u32 instruction);

/// Whether nothing but registers is used between the exclusive read at pc and every exclusive write that follows it in
/// the same function. What such a write stores depends on the value read alone, so it may succeed whenever memory holds
/// that value, whatever happened in between.
bool IsExclusiveByValue(u64 pc, const MemoryReadCodeFuncType& memory_read_code);

}  // namespace Dynarmic::A64
