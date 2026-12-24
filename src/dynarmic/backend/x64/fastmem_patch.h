/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <tuple>

#include <mcl/stdint.hpp>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::X64 {

/// An access that has to go through the user's callbacks.
using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;

struct FastmemPatchInfo {
    u64 resume_rip;
    u64 callback;
    DoNotFastmemMarker marker;
    bool recompile;
};

}  // namespace Dynarmic::Backend::X64
