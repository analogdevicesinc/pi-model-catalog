# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py vision/yolov26n
cmake_minimum_required(VERSION 3.20)
project(yolov26n_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

add_library(yolov26n_app STATIC
    app.c
    pre_post.c
)
target_include_directories(yolov26n_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(yolov26n_app PRIVATE -Wall -Wextra -Wpedantic)

# NPU_SIZE is the input resolution the entry's Ethos-U program is compiled
# for. The C side sizes its input buffer, head buffers and anchor grids from
# it. quant_params.h records each program's boundary scales for reference;
# the program quantises its float input itself. The DK-E8 image's
# sidecar records the value it was built with.
if(NOT DEFINED NPU_SIZE)
    set(NPU_SIZE 448)
endif()
target_compile_definitions(yolov26n_app PRIVATE YOLO_SIZE=${NPU_SIZE})
