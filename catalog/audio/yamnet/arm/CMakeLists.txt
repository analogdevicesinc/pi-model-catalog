# The entry's C code (application, front end, post-processing) as a static
# library. boards/alif-e8/build.py compiles these sources, in this order,
# into the DK-E8 image: python3 boards/alif-e8/build.py audio/yamnet
cmake_minimum_required(VERSION 3.20)
project(yamnet_app C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 17)

set(AUDIO_PIPELINES ${CMAKE_CURRENT_SOURCE_DIR}/audio_pipelines)

add_library(yamnet_app STATIC
    app.c
    frontend.c
    pre_post.c
    ${AUDIO_PIPELINES}/audio_mel.c
    ${AUDIO_PIPELINES}/audio_stft.c
)
target_include_directories(yamnet_app PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${AUDIO_PIPELINES} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../boards/alif-e8/firmware/include)
target_compile_options(yamnet_app PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(yamnet_app PRIVATE m)
