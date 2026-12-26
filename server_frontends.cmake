set(AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}")

function(audiocpp_external_frontend_requested AUDIOCPP_EXTERNAL_FRONTEND_NAME AUDIOCPP_EXTERNAL_FRONTEND_OUT)
    set(AUDIOCPP_EXTERNAL_FRONTEND_FOUND OFF)
    foreach(AUDIOCPP_EXTERNAL_FRONTEND_MODULE IN LISTS AUDIOCPP_SERVER_FRONTEND_MODULES)
        if (AUDIOCPP_EXTERNAL_FRONTEND_MODULE STREQUAL "${AUDIOCPP_EXTERNAL_FRONTEND_NAME}")
            set(AUDIOCPP_EXTERNAL_FRONTEND_FOUND ON)
        endif()
    endforeach()
    set(${AUDIOCPP_EXTERNAL_FRONTEND_OUT} ${AUDIOCPP_EXTERNAL_FRONTEND_FOUND} PARENT_SCOPE)
endfunction()

function(audiocpp_external_frontend_require_cpp_httplib)
    if (TARGET audiocpp_cpp_httplib)
        return()
    endif()
    add_subdirectory(
        "${PROJECT_SOURCE_DIR}/external/cpp-httplib"
        "${CMAKE_CURRENT_BINARY_DIR}/audio.cpp-server-frontends/cpp-httplib")
endfunction()

audiocpp_external_frontend_requested(bearer_auth AUDIOCPP_EXTERNAL_FRONTEND_BEARER_AUTH)
if (AUDIOCPP_EXTERNAL_FRONTEND_BEARER_AUTH)
    audiocpp_register_server_frontend(bearer_auth
        REGISTER_FUNCTION register_bearer_auth_module
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/bearer_auth.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules")
endif()

audiocpp_external_frontend_requested(audio_decode AUDIOCPP_EXTERNAL_FRONTEND_AUDIO_DECODE)
if (AUDIOCPP_EXTERNAL_FRONTEND_AUDIO_DECODE)
    set(AUDIOCPP_AUDIO_DECODE_FORMATS "ogg_vorbis;mp4_aac"
        CACHE STRING "Semicolon-separated decoded audio input formats for the server audio_decode frontend")
    set(AUDIOCPP_AUDIO_DECODE_KNOWN_FORMATS mp4_aac ogg_vorbis)
    set(AUDIOCPP_AUDIO_DECODE_COMPILE_DEFINITIONS "")
    foreach(AUDIOCPP_AUDIO_DECODE_FORMAT IN LISTS AUDIOCPP_AUDIO_DECODE_FORMATS)
        list(FIND AUDIOCPP_AUDIO_DECODE_KNOWN_FORMATS "${AUDIOCPP_AUDIO_DECODE_FORMAT}"
            AUDIOCPP_AUDIO_DECODE_FORMAT_INDEX)
        if (AUDIOCPP_AUDIO_DECODE_FORMAT_INDEX EQUAL -1)
            message(FATAL_ERROR
                "Unknown AUDIOCPP_AUDIO_DECODE_FORMATS entry '${AUDIOCPP_AUDIO_DECODE_FORMAT}'. "
                "Known formats: ${AUDIOCPP_AUDIO_DECODE_KNOWN_FORMATS}")
        endif()
        string(TOUPPER "${AUDIOCPP_AUDIO_DECODE_FORMAT}" AUDIOCPP_AUDIO_DECODE_FORMAT_UPPER)
        list(APPEND AUDIOCPP_AUDIO_DECODE_COMPILE_DEFINITIONS
            "AUDIOCPP_AUDIO_DECODE_${AUDIOCPP_AUDIO_DECODE_FORMAT_UPPER}=1")
    endforeach()
    add_subdirectory("${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/external/opus"
        "${CMAKE_CURRENT_BINARY_DIR}/frontend-opus" EXCLUDE_FROM_ALL)
    add_library(frontend_nestegg STATIC "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/external/nestegg/src/nestegg.c")
    target_include_directories(frontend_nestegg PUBLIC "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/external/nestegg/include")
    audiocpp_register_server_frontend(audio_decode
        REGISTER_FUNCTION register_audio_decode_module
        LIBRARIES frontend_opusfile frontend_nestegg
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/audio_decode.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules"
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/external/miniaudio"
        COMPILE_DEFINITIONS
            ${AUDIOCPP_AUDIO_DECODE_COMPILE_DEFINITIONS})
endif()

audiocpp_external_frontend_requested(audio_encode AUDIOCPP_EXTERNAL_FRONTEND_AUDIO_ENCODE)
if (AUDIOCPP_EXTERNAL_FRONTEND_AUDIO_ENCODE)
    set(AUDIOCPP_AUDIO_ENCODE_FORMATS "ogg_opus;webm_opus;ogg_vorbis;m4a"
        CACHE STRING "Semicolon-separated output audio formats for the server audio_encode frontend")
    set(AUDIOCPP_AUDIO_ENCODE_KNOWN_FORMATS ogg_opus webm_opus ogg_vorbis m4a)
    set(AUDIOCPP_AUDIO_ENCODE_COMPILE_DEFINITIONS "")
    foreach(AUDIOCPP_AUDIO_ENCODE_FORMAT IN LISTS AUDIOCPP_AUDIO_ENCODE_FORMATS)
        list(FIND AUDIOCPP_AUDIO_ENCODE_KNOWN_FORMATS "${AUDIOCPP_AUDIO_ENCODE_FORMAT}"
            AUDIOCPP_AUDIO_ENCODE_FORMAT_INDEX)
        if (AUDIOCPP_AUDIO_ENCODE_FORMAT_INDEX EQUAL -1)
            message(FATAL_ERROR
                "Unknown AUDIOCPP_AUDIO_ENCODE_FORMATS entry '${AUDIOCPP_AUDIO_ENCODE_FORMAT}'. "
                "Known formats: ${AUDIOCPP_AUDIO_ENCODE_KNOWN_FORMATS}")
        endif()
        string(TOUPPER "${AUDIOCPP_AUDIO_ENCODE_FORMAT}" AUDIOCPP_AUDIO_ENCODE_FORMAT_UPPER)
        list(APPEND AUDIOCPP_AUDIO_ENCODE_COMPILE_DEFINITIONS
            "AUDIOCPP_AUDIO_ENCODE_${AUDIOCPP_AUDIO_ENCODE_FORMAT_UPPER}=1")
    endforeach()
    audiocpp_register_server_frontend(audio_encode
        REGISTER_FUNCTION register_audio_encode_module
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/audio_encode.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules"
        COMPILE_DEFINITIONS
            ${AUDIOCPP_AUDIO_ENCODE_COMPILE_DEFINITIONS})
endif()

audiocpp_external_frontend_requested(mp3_encode AUDIOCPP_EXTERNAL_FRONTEND_MP3_ENCODE)
if (AUDIOCPP_EXTERNAL_FRONTEND_MP3_ENCODE)
    set(AUDIOCPP_LAME_ROOT ""
        CACHE PATH "Optional libmp3lame install prefix for the server mp3_encode frontend")
    find_path(AUDIOCPP_LAME_INCLUDE_DIR
        NAMES lame/lame.h
        HINTS "${AUDIOCPP_LAME_ROOT}" "$ENV{CONDA_PREFIX}"
        PATH_SUFFIXES include Library/include)
    find_library(AUDIOCPP_LAME_LIBRARY
        NAMES mp3lame lame
        HINTS "${AUDIOCPP_LAME_ROOT}" "$ENV{CONDA_PREFIX}"
        PATH_SUFFIXES lib Library/lib)
    if (NOT AUDIOCPP_LAME_INCLUDE_DIR OR NOT AUDIOCPP_LAME_LIBRARY)
        message(FATAL_ERROR
            "AUDIOCPP_SERVER_FRONTEND_MODULES=mp3_encode requires libmp3lame headers and library "
            "(lame/lame.h and libmp3lame). Install libmp3lame with your package manager, "
            "use a conda environment that provides lame, or pass -DAUDIOCPP_LAME_ROOT=<prefix>.")
    endif()
    audiocpp_register_server_frontend(mp3_encode
        REGISTER_FUNCTION register_mp3_encode_module
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/mp3_encode.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules"
            "${AUDIOCPP_LAME_INCLUDE_DIR}"
        LIBRARIES
            "${AUDIOCPP_LAME_LIBRARY}")
endif()

audiocpp_external_frontend_requested(https AUDIOCPP_EXTERNAL_FRONTEND_HTTPS)
if (AUDIOCPP_EXTERNAL_FRONTEND_HTTPS)
    audiocpp_external_frontend_require_cpp_httplib()
    audiocpp_register_server_frontend(https
        REGISTER_FUNCTION register_https_listener
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/https.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules"
        LIBRARIES
            audiocpp_cpp_httplib)
endif()

audiocpp_external_frontend_requested(websocket AUDIOCPP_EXTERNAL_FRONTEND_WEBSOCKET)
if (AUDIOCPP_EXTERNAL_FRONTEND_WEBSOCKET)
    audiocpp_external_frontend_require_cpp_httplib()
    audiocpp_register_server_frontend(websocket
        REGISTER_FUNCTION register_websocket_listener
        SOURCES
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules/websocket.cpp"
        INCLUDE_DIRS
            "${AUDIOCPP_EXTERNAL_SERVER_FRONTENDS_SOURCE_DIR}/modules"
        LIBRARIES
            audiocpp_cpp_httplib)
endif()
