cmake_minimum_required(VERSION 3.24)
project(Machonk LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT APPLE)
    message(FATAL_ERROR "Machonk requires Apple Silicon macOS with Metal 4")
endif()

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(NOT CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET "15.0" CACHE STRING "Minimum macOS version")
endif()

set(MACHONK_SDK_PATH
    "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk")
set(MACHONK_FRAMEWORKS_PATH
    "${MACHONK_SDK_PATH}/System/Library/Frameworks")

# ---------------------------------------------------------------------------
# Host runtime sources
# ---------------------------------------------------------------------------
file(GLOB MACHONK_CPP_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
file(GLOB MACHONK_OBJCXX_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.mm")

add_executable(machonk ${MACHONK_CPP_SOURCES} ${MACHONK_OBJCXX_SOURCES})
target_include_directories(machonk PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(machonk PRIVATE
    -O3
    -fobjc-arc
    -fno-omit-frame-pointer
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-deprecated-declarations)
target_compile_definitions(machonk PRIVATE
    MACHONK_DEFAULT_METALLIB="${CMAKE_BINARY_DIR}/machonk.metallib")
target_link_options(machonk PRIVATE
    "SHELL:-framework Foundation"
    "SHELL:-framework Metal"
    "SHELL:-framework MetalPerformancePrimitives")
set_source_files_properties(${MACHONK_OBJCXX_SOURCES} PROPERTIES COMPILE_FLAGS "-fobjc-arc")

# ---------------------------------------------------------------------------
# Metal 4 shader library -> build/machonk.metallib
# ---------------------------------------------------------------------------
file(GLOB MACHONK_SHADER_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.metal")

if(MACHONK_SHADER_SOURCES)
    set(MACHONK_AIR_DIR "${CMAKE_BINARY_DIR}/air")
    set(MACHONK_AIR_FILES "")
    set(MACHONK_METAL_HEADERS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/machonk/format.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/machonk/kernel_abi.h")
    file(GLOB MACHONK_SHADER_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/*.h")
    list(APPEND MACHONK_METAL_HEADERS ${MACHONK_SHADER_HEADERS})

    foreach(SHADER_SRC ${MACHONK_SHADER_SOURCES})
        get_filename_component(SHADER_NAME ${SHADER_SRC} NAME_WE)
        set(AIR_FILE "${MACHONK_AIR_DIR}/${SHADER_NAME}.air")
        add_custom_command(
            OUTPUT "${AIR_FILE}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${MACHONK_AIR_DIR}"
            COMMAND xcrun -sdk macosx metal -std=metal4.0 -O3
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include/machonk"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/include"
                -F "${MACHONK_FRAMEWORKS_PATH}"
                -c "${SHADER_SRC}" -o "${AIR_FILE}"
            DEPENDS "${SHADER_SRC}" ${MACHONK_METAL_HEADERS}
            COMMENT "Compiling Metal 4 shader ${SHADER_NAME}.metal"
            VERBATIM)
        list(APPEND MACHONK_AIR_FILES "${AIR_FILE}")
    endforeach()

    add_custom_command(
        OUTPUT "${CMAKE_BINARY_DIR}/machonk.metallib"
        COMMAND xcrun -sdk macosx metallib ${MACHONK_AIR_FILES}
            -o "${CMAKE_BINARY_DIR}/machonk.metallib"
        DEPENDS ${MACHONK_AIR_FILES}
        COMMENT "Linking Metal 4 library machonk.metallib"
        VERBATIM)

    add_custom_target(machonk_shaders ALL
        DEPENDS "${CMAKE_BINARY_DIR}/machonk.metallib")
    add_dependencies(machonk machonk_shaders)
    set_target_properties(machonk PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

# Convenience: copy metallib next to binary location is identical (build/machonk.metallib).
