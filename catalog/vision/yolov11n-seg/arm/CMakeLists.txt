# The entry's C code (application, front end, post-processing) as a static
# library.
cmake_minimum_required(VERSION 3.20)
project(yolov11n_seg_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

add_library(yolov11n_seg_app STATIC app.c pre_post.c)
target_include_directories(yolov11n_seg_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(yolov11n_seg_app PRIVATE -Wall -Wextra -Wpedantic)

# NPU_SIZE is the input resolution the entry's Ethos-U program is compiled
# for. The C side sizes its input buffer, head buffers and anchor grids from
# it.
if(NOT DEFINED NPU_SIZE)
    set(NPU_SIZE 256)
endif()
target_compile_definitions(yolov11n_seg_app PRIVATE YOLO_SIZE=${NPU_SIZE})
