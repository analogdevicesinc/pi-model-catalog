# Copyright © 2026 Analog Devices, Inc.
# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py vision/repvit-m0.9
cmake_minimum_required(VERSION 3.20)
project(repvit_m0_9_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

add_library(repvit_m0_9_app STATIC
    app.c
    pre_post.c
)
target_include_directories(repvit_m0_9_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(repvit_m0_9_app PRIVATE -Wall -Wextra -Wpedantic)
