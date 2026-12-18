# Copyright © 2026 Analog Devices, Inc.
# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/cp-mobile-asc
cmake_minimum_required(VERSION 3.20)
project(cp_mobile_asc_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# Shared, golden-tested STFT / mel / ring-buffer primitives.
set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(cp_mobile_asc_app STATIC
    app.c
    pre_post.c
    ${AUDIO_PIPELINES}/audio_mel.c
    ${AUDIO_PIPELINES}/audio_ringbuf.c
    ${AUDIO_PIPELINES}/audio_stft.c
    cp_mobile_asc_mel.c
)
target_include_directories(cp_mobile_asc_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
# 256 mel bands / 1025 freq bins exceed the shared lib's default static-scratch
# ceilings; raise them for every TU in this target (including audio_mel.c).
target_compile_definitions(cp_mobile_asc_app PRIVATE
    MEL_MAX_N_MELS=256
    MEL_MAX_N_FREQ=1025
)
target_compile_options(cp_mobile_asc_app PRIVATE -Wall -Wextra -Wpedantic)
