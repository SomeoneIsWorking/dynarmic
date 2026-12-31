/* This file is part of the dynarmic project.
 * Copyright (c) 2025 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include "dynarmic/frontend/A64/translate/a64_translate.h"
#include "dynarmic/ir/terminal.h"

namespace Dynarmic::A64 {

/// Whether every way on from `terminal` is seen to set NZCV before anything reads it. Looks only a few instructions ahead.
bool AreFlagsOverwritten(const IR::Terminal& terminal, const MemoryReadCodeFuncType& read_code);

}  // namespace Dynarmic::A64
