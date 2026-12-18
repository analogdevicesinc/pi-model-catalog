# Copyright © 2026 Analog Devices, Inc.
# The entry's C code (application, front end, post-processing) as a static
# library.
cmake_minimum_required(VERSION 3.20)
project(xlsr_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

add_library(xlsr_app STATIC app.c pre_post.c)
target_include_directories(xlsr_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(xlsr_app PRIVATE -Wall -Wextra -Wpedantic)
