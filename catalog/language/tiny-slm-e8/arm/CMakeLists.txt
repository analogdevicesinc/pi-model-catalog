# Copyright © 2026 Analog Devices, Inc.
# The entry's C code (application, forward pass, kernels, output head, sampler)
# as a static library. boards/alif-e8/build.py compiles these sources, in this
# order, into the DK-E8 image; ./build.sh alif-e8 runs it.
#
# Two option groups. Most of the firmware is built -O3 -ffast-math. The head,
# the sampler, the polynomial expf/erff and every kernel with a scalar twin are
# built -O2 with strict IEEE arithmetic, so the Helium kernels stay bit-exact
# against their references and the sampler reads the logits the host reference
# computes.
cmake_minimum_required(VERSION 3.20)
project(tiny_slm_e8_app C)
set(CMAKE_C_STANDARD 11)

set(E8_FIRMWARE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware)

# The device headers npu.c and platform/ compile against: CMSIS-Core, the Alif
# Ensemble pack and the Ethos-U core driver. python3 boards/alif-e8/setup.py
# fetches them into boards/alif-e8/deps/; pass -DE8_DEPS=<dir> for another copy,
# or set the three directories one by one.
if(NOT DEFINED E8_DEPS)
    set(E8_DEPS ${E8_FIRMWARE}/../deps)
endif()
if(NOT DEFINED CMSIS_CORE_DIR)
    set(CMSIS_CORE_DIR ${E8_DEPS}/packs/ARM/CMSIS/6.3.0/CMSIS/Core/Include)
endif()
if(NOT DEFINED ALIF_DFP_DIR)
    set(ALIF_DFP_DIR ${E8_DEPS}/packs/AlifSemiconductor/Ensemble/2.1.0)
endif()
if(NOT DEFINED ETHOSU_DRIVER_DIR)
    set(ETHOSU_DRIVER_DIR ${E8_DEPS}/executorch/backends/arm/third-party/ethos-u-core-driver)
endif()
set(ALIF_SOC ${ALIF_DFP_DIR}/Device/soc/AE822FA0E5597)

add_library(tiny_slm_e8_app STATIC
    app.c
    status.c
    model.c
    npu.c
    forward_e8.c
    kernels/kern_attn.c
    head.c
    sample.c
    fastmath.c
    kernels/kern_ref.c
    kernels/kern_mve_act.c
    kernels/kern_mve_q4.c
    kernels/kern_mve_q8.c
    kernels/kern_head.c
    kernels/kern_dispatch.c
    kernels/kern_selftest.c
    platform/e8_time.c
    platform/e8_mem.c
    platform/e8_cache.c
    pre_post.c
)
target_include_directories(tiny_slm_e8_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${E8_FIRMWARE}/include
    ${E8_FIRMWARE}/hal
    ${E8_FIRMWARE}/psram
    ${E8_FIRMWARE}/rte
    ${CMSIS_CORE_DIR}
    ${ALIF_DFP_DIR}/Device/core/common/include
    ${ALIF_DFP_DIR}/Device/core/common/config
    ${ALIF_DFP_DIR}/Device/core/rtss_hp/config
    ${ALIF_DFP_DIR}/Device/system/include
    ${ALIF_SOC}/include
    ${ALIF_SOC}/include/rtss_hp
    ${ALIF_SOC}/rte
    ${ALIF_SOC}/config
    ${ETHOSU_DRIVER_DIR}/include
)
target_compile_definitions(tiny_slm_e8_app PRIVATE
    RTSS_HP
    ETHOSU85
    SLM_FAST_MATH=1
    LLM_INT8_ACT=1
    LLM_PROFILE=1
    SLM_HAVE_U85=1
    SLM_FORWARD_E8=1
    NDEBUG
)
set_source_files_properties(
    app.c status.c model.c npu.c forward_e8.c kernels/kern_attn.c
    platform/e8_time.c platform/e8_mem.c platform/e8_cache.c pre_post.c
    PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
set_source_files_properties(
    head.c sample.c fastmath.c kernels/kern_ref.c kernels/kern_mve_act.c
    kernels/kern_mve_q4.c kernels/kern_mve_q8.c kernels/kern_head.c
    kernels/kern_dispatch.c kernels/kern_selftest.c
    PROPERTIES COMPILE_OPTIONS "-O2;-fno-fast-math;-ffp-contract=off")
