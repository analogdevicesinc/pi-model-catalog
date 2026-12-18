# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/fastenhancer
cmake_minimum_required(VERSION 3.20)
project(fastenhancer_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(fastenhancer_app STATIC
    app.c
    pre_post.c
    ${AUDIO_PIPELINES}/audio_stft.c
)
target_include_directories(fastenhancer_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include
)
# The STFT context sizes its tables from STFT_MAX_N_FFT; this front end needs 512.
target_compile_definitions(fastenhancer_app PRIVATE STFT_MAX_N_FFT=512)
target_compile_options(fastenhancer_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(fastenhancer_app PRIVATE m)
