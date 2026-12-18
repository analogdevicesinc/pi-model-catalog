# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/deepfilternet3
cmake_minimum_required(VERSION 3.20)
project(dfn3_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(dfn3_app STATIC
    app.c
    dfn3_erb_weights.c
    dfn3_stft.c
    dfn3_stft_tables.c
    pre_post.c
    ${AUDIO_PIPELINES}/audio_erb.c
)
target_include_directories(dfn3_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
target_compile_options(dfn3_app PRIVATE -Wall -Wextra -Wpedantic)
