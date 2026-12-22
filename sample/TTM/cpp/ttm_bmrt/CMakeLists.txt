cmake_minimum_required(VERSION 3.10)
project(ttm)

set(CMAKE_CXX_FLAGS "-O3")
# set(CMAKE_BUILD_TYPE "Debug")
SET(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR})

if (NOT DEFINED TARGET_ARCH)
    set(TARGET_ARCH pcie)
endif()

if (${TARGET_ARCH} STREQUAL "soc")
    set(CMAKE_C_COMPILER aarch64-linux-gnu-gcc)
    set(CMAKE_ASM_COMPILER aarch64-linux-gnu-gcc)
    set(CMAKE_CXX_COMPILER aarch64-linux-gnu-g++)
    set(BM_LIBS bmlib bmrt)
    include_directories("${SDK}/include/")
    link_directories("${SDK}/lib/")
    aux_source_directory(. SRC_FILES)
    add_executable(ttm.soc ${SRC_FILES})
    # ${SDK}/lib/libstdc++.so is an empty placeholder in the SE9 SoC SDK, so
    # -lstdc++ links nothing; name the real soname instead.
    target_link_libraries(ttm.soc ${BM_LIBS} -lpthread -l:libstdc++.so.6 -lm)
else ()
    # use libbmrt libbmlib
    find_package(libsophon REQUIRED)
    include_directories(${LIBSOPHON_INCLUDE_DIRS})
    link_directories(${LIBSOPHON_LIB_DIRS})

    aux_source_directory(. SRC_FILES)
    add_executable(ttm ${SRC_FILES})
    target_link_libraries(ttm ${the_libbmlib.so} ${the_libbmrt.so} -lpthread -lstdc++ -lm)
endif ()
