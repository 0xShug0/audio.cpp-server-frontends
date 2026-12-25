# Local source archives only. Keep upstream tests and build options private.
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()
set(BUILD_TESTING OFF)
set(BUILD_SHARED_LIBS OFF)
set(OPUS_PACKAGE_VERSION 1.6.1)
include(FetchContent)
foreach(package IN ITEMS ogg-v1.3.6 opus-v1.6.1 opusfile-v0.12)
    string(REGEX REPLACE "-v.*" "" name "${package}")
    FetchContent_Declare(frontend_${name} URL "${CMAKE_CURRENT_SOURCE_DIR}/${package}.tar.gz")
    FetchContent_MakeAvailable(frontend_${name})
endforeach()

# opusfile has no CMake project. Only build local file and memory decoding.
add_library(frontend_opusfile STATIC
    "${frontend_opusfile_SOURCE_DIR}/src/info.c"
    "${frontend_opusfile_SOURCE_DIR}/src/internal.c"
    "${frontend_opusfile_SOURCE_DIR}/src/opusfile.c"
    "${frontend_opusfile_SOURCE_DIR}/src/stream.c")
target_include_directories(frontend_opusfile PUBLIC "${frontend_opusfile_SOURCE_DIR}/include")
target_link_libraries(frontend_opusfile PUBLIC opus ogg)
set_target_properties(frontend_opusfile PROPERTIES C_EXTENSIONS ON)
