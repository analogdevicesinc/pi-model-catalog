# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
# CMake toolchain file for the DK-E8's Cortex-M55, using the Arm GNU Toolchain
# that build.py fetches (or the one E8_GCC_BIN names). For building an entry's
# arm/CMakeLists.txt as a static library, from the repository root (CMake reads a
# relative toolchain path against the build directory, so give it absolutely):
#
#   cmake -S catalog/audio/ds-cnn-s/arm -B /tmp/ds-cnn-s-lib \
#         -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
#   cmake --build /tmp/ds-cnn-s-lib

set(CMAKE_SYSTEM_NAME      Generic)
set(CMAKE_SYSTEM_PROCESSOR arm)

if(DEFINED ENV{E8_GCC_BIN})
    set(_e8_bin $ENV{E8_GCC_BIN})
else()
    file(GLOB _e8_bin LIST_DIRECTORIES true "${CMAKE_CURRENT_LIST_DIR}/deps/arm-gnu-toolchain-14.2.rel1-*/bin")
endif()
if(NOT _e8_bin)
    message(FATAL_ERROR "no Arm GNU Toolchain: run python3 boards/alif-e8/build.py --fetch-deps or set E8_GCC_BIN")
endif()
set(CMAKE_C_COMPILER   ${_e8_bin}/arm-none-eabi-gcc)
set(CMAKE_CXX_COMPILER ${_e8_bin}/arm-none-eabi-g++)
set(CMAKE_ASM_COMPILER ${_e8_bin}/arm-none-eabi-gcc)
set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

set(CMAKE_C_FLAGS_INIT   "-mcpu=cortex-m55 -mthumb -mfloat-abi=hard -ffunction-sections -fdata-sections")
set(CMAKE_CXX_FLAGS_INIT "-mcpu=cortex-m55 -mthumb -mfloat-abi=hard -ffunction-sections -fdata-sections")
