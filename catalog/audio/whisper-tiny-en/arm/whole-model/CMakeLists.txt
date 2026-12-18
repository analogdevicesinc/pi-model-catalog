# The entry's C code (application, front end, post-processing) as a static
# library.
cmake_minimum_required(VERSION 3.20)
project(whisper_tiny_en_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

set(AUDIO_PIPELINES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(whisper_tiny_en_app STATIC
    app.c
    pre_post.c
    whisper_tiny_en_mel.c
    whisper_tiny_en_tokenizer.c
    ${AUDIO_PIPELINES_DIR}/audio_stft.c
    ${AUDIO_PIPELINES_DIR}/audio_mel.c
)
target_include_directories(whisper_tiny_en_app PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${AUDIO_PIPELINES_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../boards/alif-e8/firmware/include
)
target_compile_options(whisper_tiny_en_app PRIVATE -Wall -Wextra -Wpedantic)
