# Copyright © 2026 Analog Devices, Inc.
# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py vision/edgenext-xx-small
cmake_minimum_required(VERSION 3.20)
project(edgenext_xx_small_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

add_library(edgenext_xx_small_app STATIC
    app.c
    pre_post.c
)
target_include_directories(edgenext_xx_small_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(edgenext_xx_small_app PRIVATE -Wall -Wextra -Wpedantic)
