# The entry's C code (application, front end, post-processing) as a static
# library.
cmake_minimum_required(VERSION 3.20)
project(efficientsed_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

# Shared, golden-tested STFT and mel primitives.
set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(efficientsed_app STATIC
    app.c
    pre_post.c
    labels.c
    efficientsed_mel.c
    ${AUDIO_PIPELINES}/audio_stft.c
    ${AUDIO_PIPELINES}/audio_mel.c
)
target_include_directories(efficientsed_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
target_compile_options(efficientsed_app PRIVATE -Wall -Wextra -Wpedantic)
