# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/efficientat-mn04
cmake_minimum_required(VERSION 3.20)
project(efficientat_mn04_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# CMSIS-DSP 1.16.0 and the CMSIS 6.3.0 Core headers, as
# `python3 boards/alif-e8/build.py --fetch-deps` fetches them; pass -DCMSIS_DSP_DIR and
# -DCMSIS_CORE_DIR to use other copies.
if(NOT DEFINED CMSIS_DSP_DIR)
    set(CMSIS_DSP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/deps/CMSIS-DSP)
endif()
if(NOT DEFINED CMSIS_CORE_DIR)
    set(CMSIS_CORE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/deps/packs/ARM/CMSIS/6.3.0/CMSIS/Core/Include)
endif()

# The log-mel front end (pre_post.c) runs a 1024-point real FFT per frame through
# arm_rfft_fast_f32 and the power spectrum through arm_cmplx_mag_squared_f32.
# ARM_MATH_HELIUM selects CMSIS-DSP's Helium (MVE) kernels for the Cortex-M55; GCC
# compiles them with -flax-vector-conversions. The CMSIS-DSP sources build as their
# own library so the app's warning flags do not apply to them.
add_library(efficientat_mn04_dsp STATIC
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_rfft_fast_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_rfft_fast_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_radix8_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_bitreversal2.c
    ${CMSIS_DSP_DIR}/Source/ComplexMathFunctions/arm_cmplx_mag_squared_f32.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_common_tables.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_const_structs.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_mve_tables.c
)
target_compile_definitions(efficientat_mn04_dsp PUBLIC ARM_MATH_HELIUM)
target_compile_options(efficientat_mn04_dsp PRIVATE -flax-vector-conversions)
target_include_directories(efficientat_mn04_dsp PUBLIC
    ${CMSIS_DSP_DIR}/Include
    ${CMSIS_DSP_DIR}/PrivateInclude
    ${CMSIS_CORE_DIR}
)

add_library(efficientat_mn04_app STATIC
    app.c
    pre_post.c
    efficientat_mel.c
)
target_include_directories(efficientat_mn04_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
target_compile_options(efficientat_mn04_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(efficientat_mn04_app PRIVATE efficientat_mn04_dsp)
