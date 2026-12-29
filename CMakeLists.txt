cmake_minimum_required(VERSION 3.22)
project(algo_core LANGUAGES CXX)

if(POLICY CMP0091)
    cmake_policy(SET CMP0091 NEW)
endif()
if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

add_library(algo_core STATIC
    src/text_scan_scalar.cpp
    src/bitset_scan_scalar.cpp
    src/parser_simd_avx2.cpp
    src/var_simd_avx2.cpp
)
target_compile_features(algo_core PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(algo_core
        PUBLIC
            /fp:precise
        PRIVATE
            /nologo
            $<$<CONFIG:Release>:/O2>
            /W4
            /wd4324
            /utf-8
            /EHsc
    )
    set_source_files_properties(
        src/parser_simd_avx2.cpp
        src/var_simd_avx2.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
    )
endif()
target_include_directories(algo_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")

option(ALGO_CORE_BUILD_TESTS "Build algo_core standalone unit tests" OFF)
if(ALGO_CORE_BUILD_TESTS)
    enable_testing()
    add_executable(test_algo_core tests/test_algo_core.cpp)
    target_link_libraries(test_algo_core PRIVATE algo_core)
    add_test(NAME algo_core_unit COMMAND test_algo_core)
    set_tests_properties(algo_core_unit PROPERTIES TIMEOUT 90)
    if(MSVC)
        target_compile_options(test_algo_core PRIVATE /nologo /W4 /wd4324 /utf-8 /EHsc)
    endif()
endif()
