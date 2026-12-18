# The entry's C code (the application, the Cortex-M55 loop around the 39 Ethos-U85 programs, the
# log-mel front end and its CMSIS-DSP kernels, the image reader, the weight streamer) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order, into the DK-E8 image,
# and nothing else is needed to build it. whole-model/ is a separate application.
#
# Every source is built -O2 with no fused multiply-add contraction: the Cortex-M55 kernels in
# app/wh_quant.c match their reference implementation to the last bit, and a fused multiply-add
# rounds differently. CMSIS-DSP's Helium kernels need -flax-vector-conversions to compile.
cmake_minimum_required(VERSION 3.20)
project(whisper_tiny_en_e8 C)
set(CMAKE_C_STANDARD 11)

set(E8_FIRMWARE ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware)

# The device headers and DSP sources the build compiles against: CMSIS-Core, CMSIS-DSP 1.16.0,
# the Alif Ensemble pack and the Ethos-U core driver. `python3 boards/alif-e8/build.py --fetch-deps`
# fetches them into boards/alif-e8/deps/; pass -DE8_DEPS=<dir> for another copy, or set the four
# directories one by one.
if(NOT DEFINED E8_DEPS)
    set(E8_DEPS ${E8_FIRMWARE}/../deps)
endif()
if(NOT DEFINED CMSIS_CORE_DIR)
    set(CMSIS_CORE_DIR ${E8_DEPS}/packs/ARM/CMSIS/6.3.0/CMSIS/Core/Include)
endif()
if(NOT DEFINED CMSIS_DSP_DIR)
    set(CMSIS_DSP_DIR ${E8_DEPS}/CMSIS-DSP)
endif()
if(NOT DEFINED ALIF_DFP_DIR)
    set(ALIF_DFP_DIR ${E8_DEPS}/packs/AlifSemiconductor/Ensemble/2.1.0)
endif()
if(NOT DEFINED ETHOSU_DRIVER_DIR)
    set(ETHOSU_DRIVER_DIR ${E8_DEPS}/executorch/backends/arm/third-party/ethos-u-core-driver)
endif()
set(ALIF_SOC ${ALIF_DFP_DIR}/Device/soc/AE822FA0E5597)

add_library(whisper_tiny_en_e8 STATIC
    app.c
    platform/wh_time.c
    platform/wh_mem.c
    platform/wh_string.c
    platform/wh_cache.c
    platform/wh_stream.c
    platform/wh_npu.c
    platform/wh_pdm_none.c
    app/wh_model.c
    app/wh_audio.c
    app/wh_mel.c
    pre_post.c
    app/wh_stages.c
    app/wh_engine.c
    app/wh_quant.c
    app/wh_encoder.c
    app/wh_decoder_tiny.c
    app/wh_tk.c
    app/wh_live.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_radix8_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_bitreversal2.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_common_tables.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_const_structs.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_mve_tables.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mag_squared_f32.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mult_cmplx_f32.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mult_real_f32.c
    ${CMSIS_DSP_DIR}/Source/FastMathFunctions/arm_vlog_f32.c
    ${CMSIS_DSP_DIR}/Source/SupportFunctions/arm_q15_to_float.c
    ${ALIF_DFP_DIR}/drivers/source/dma_ctrl.c
    ${ALIF_DFP_DIR}/drivers/source/dma_op.c
    ${ALIF_DFP_DIR}/Alif_CMSIS/Source/Driver_DMA.c
)
target_include_directories(whisper_tiny_en_e8 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/platform
    ${CMSIS_DSP_DIR}/Include
    ${CMSIS_DSP_DIR}/PrivateInclude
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
    ${ALIF_DFP_DIR}/drivers/include
    ${ALIF_DFP_DIR}/Alif_CMSIS/Include
    ${ALIF_DFP_DIR}/Alif_CMSIS/Include/config
    ${ETHOSU_DRIVER_DIR}/include
)
target_compile_definitions(whisper_tiny_en_e8 PRIVATE
    RTSS_HP
    ETHOSU85
    RTE_Drivers_DMA
    WH_CONFIG_ID=3
    WH_SRAM_COMBINED_LIMIT=8380416
    WH_CFG_HAS_PSRAM=1
    WH_CFG_HAS_SD=0
    WH_HAVE_DMA=1
    WH_LIVE_CTRL_DEFAULT=2u
    WH_LIVE_HOST_WATCHDOG=0
)
set_source_files_properties(
    app.c platform/wh_time.c platform/wh_mem.c platform/wh_string.c platform/wh_cache.c
    platform/wh_stream.c platform/wh_npu.c platform/wh_pdm_none.c app/wh_model.c app/wh_audio.c
    app/wh_mel.c pre_post.c app/wh_stages.c app/wh_engine.c app/wh_quant.c app/wh_encoder.c
    app/wh_decoder_tiny.c app/wh_tk.c app/wh_live.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_radix8_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_bitreversal2.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_common_tables.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_const_structs.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_mve_tables.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mag_squared_f32.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mult_cmplx_f32.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mult_real_f32.c
    ${CMSIS_DSP_DIR}/Source/FastMathFunctions/arm_vlog_f32.c
    ${CMSIS_DSP_DIR}/Source/SupportFunctions/arm_q15_to_float.c
    PROPERTIES COMPILE_OPTIONS "-O2;-ffp-contract=off;-flax-vector-conversions")
