# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/ds-cnn-s
cmake_minimum_required(VERSION 3.20)
project(ds_cnn_s_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# Shared STFT / mel / ring-buffer DSP primitives (golden-tested against the
# Python reference). The log-mel front-end in pre_post.c links these.
set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(ds_cnn_s_app STATIC
    app.c
    ds_cnn_s_mel.c
    pre_post.c
    ${AUDIO_PIPELINES}/audio_mel.c
    ${AUDIO_PIPELINES}/audio_ringbuf.c
    ${AUDIO_PIPELINES}/audio_stft.c
)
target_include_directories(ds_cnn_s_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
target_compile_options(ds_cnn_s_app PRIVATE -Wall -Wextra -Wpedantic)
