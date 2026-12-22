#===----------------------------------------------------------------------===#
#
# Copyright (C) 2026 Sophgo Technologies Inc.  All rights reserved.
#
# SOPHON-DEMO is licensed under the 2-Clause BSD License except for the
# third-party components.
#
#===----------------------------------------------------------------------===#

cmake_minimum_required(VERSION 3.13)
set(TARGET_ARCH soc CACHE STRING "CV84X6 SoC")
set(SDK "/opt/sophon/libsophon-current" CACHE PATH "libsophon root")
set(FFMPEG "/opt/sophon/sophon-ffmpeg-latest" CACHE PATH "Sophon FFmpeg root")
set(FFMPEG_INCLUDE_DIR "${FFMPEG}/include" CACHE PATH "Sophon FFmpeg headers")
if(NOT TARGET_ARCH STREQUAL "soc")
  message(FATAL_ERROR "The FBC pipeline requires CV84X6 SoC")
endif()
if(NOT CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "aarch64|arm64" AND NOT CMAKE_CXX_COMPILER)
  execute_process(COMMAND uname -m OUTPUT_VARIABLE HOST_ARCH OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(NOT HOST_ARCH MATCHES "aarch64|arm64")
    set(CMAKE_SYSTEM_NAME Linux)
    set(CMAKE_SYSTEM_PROCESSOR aarch64)
    set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
  endif()
endif()
project(cv_vlm_refine LANGUAGES CXX)
add_library(refine SHARED source.cpp vlm_llamacpp.cpp)
target_compile_features(refine PRIVATE cxx_std_17)
target_compile_options(refine PRIVATE -O3 -Wall -Wextra -Wno-deprecated-declarations)
target_include_directories(refine SYSTEM PRIVATE ${SDK}/include ${FFMPEG_INCLUDE_DIR})
target_link_directories(refine PRIVATE ${SDK}/lib ${FFMPEG}/lib)
target_link_libraries(refine PRIVATE bmrt bmlib bmcv avformat avcodec avutil ${CMAKE_DL_LIBS})
target_link_options(refine PRIVATE -Wl,--no-undefined)
