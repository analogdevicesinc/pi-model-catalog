# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/gtcrn
cmake_minimum_required(VERSION 3.20)
project(gtcrn_app C CXX)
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

# This hybrid DSP+NN model runs a 512-point RFFT (STFT and inverse STFT) in C:
# stft.c calls arm_rfft_fast_f32 and arm_mult_f32. The CMSIS-DSP sources build
# as their own library so the app's warning flags do not apply to them.
# ARM_MATH_AUTOVECTORIZE selects the portable code path.
add_library(gtcrn_dsp STATIC
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_rfft_fast_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_rfft_fast_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_radix8_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_cfft_init_f32.c
    ${CMSIS_DSP_DIR}/Source/TransformFunctions/arm_bitreversal2.c
    ${CMSIS_DSP_DIR}/Source/BasicMathFunctions/arm_mult_f32.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_common_tables.c
    ${CMSIS_DSP_DIR}/Source/CommonTables/arm_const_structs.c
)
target_compile_definitions(gtcrn_dsp PUBLIC ARM_MATH_AUTOVECTORIZE)
target_include_directories(gtcrn_dsp PUBLIC
    ${CMSIS_DSP_DIR}/Include
    ${CMSIS_CORE_DIR}
)

add_library(gtcrn_app STATIC
    app.c
    pre_post.c
    stft.c
)
target_include_directories(gtcrn_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(gtcrn_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(gtcrn_app PRIVATE gtcrn_dsp)
