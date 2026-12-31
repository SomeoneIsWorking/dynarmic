/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>

namespace Dynarmic::Backend::X64 {

struct JitStateInfo {
    template<typename JitStateType>
    JitStateInfo(const JitStateType&)
            : pointer_bias(JitStateType::PointerBias)
            , offsetof_guest_MXCSR(offsetof(JitStateType, guest_MXCSR) - JitStateType::PointerBias)
            , offsetof_asimd_MXCSR(offsetof(JitStateType, asimd_MXCSR) - JitStateType::PointerBias)
            , offsetof_rsb_ptr(offsetof(JitStateType, rsb_ptr) - JitStateType::PointerBias)
            , rsb_ptr_mask(JitStateType::RSBPtrMask)
            , offsetof_rsb_location_descriptors(offsetof(JitStateType, rsb_location_descriptors) - JitStateType::PointerBias)
            , offsetof_rsb_codeptrs(offsetof(JitStateType, rsb_codeptrs) - JitStateType::PointerBias)
            , offsetof_cpsr_nzcv(offsetof(JitStateType, cpsr_nzcv) - JitStateType::PointerBias)
            , offsetof_fpsr_exc(offsetof(JitStateType, fpsr_exc) - JitStateType::PointerBias)
            , offsetof_fpsr_qc(offsetof(JitStateType, fpsr_qc) - JitStateType::PointerBias)
            , offsetof_halt_reason(offsetof(JitStateType, halt_reason) - JitStateType::PointerBias) {}

    /// The state register points this far into the state; the offsets are from there.
    const size_t pointer_bias;
    const size_t offsetof_guest_MXCSR;
    const size_t offsetof_asimd_MXCSR;
    const size_t offsetof_rsb_ptr;
    const size_t rsb_ptr_mask;
    const size_t offsetof_rsb_location_descriptors;
    const size_t offsetof_rsb_codeptrs;
    const size_t offsetof_cpsr_nzcv;
    const size_t offsetof_fpsr_exc;
    const size_t offsetof_fpsr_qc;
    const size_t offsetof_halt_reason;
};

}  // namespace Dynarmic::Backend::X64
