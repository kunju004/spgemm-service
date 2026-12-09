cmake_minimum_required(VERSION 3.20)
project(spgemm_service VERSION 0.1.0 LANGUAGES CXX)

# ---- language / build defaults ------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(SPGEMM_BUILD_TESTS "Build GoogleTest correctness gate" ON)
option(SPGEMM_BUILD_APPS  "Build benchmark executables"       ON)
option(SPGEMM_NATIVE      "Use -march=native (NOT for reproducible CI)" OFF)
option(SPGEMM_WERROR      "Treat warnings as errors"          OFF)

# ---- provenance baked into every results file ---------------------------------
execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
                OUTPUT_VARIABLE SPGEMM_GIT_SHA
                OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT SPGEMM_GIT_SHA)
  set(SPGEMM_GIT_SHA "unknown")
endif()

# ---- core library --------------------------------------------------------------
add_library(spgemm STATIC
  src/csr.cpp
  src/mtx_io.cpp
  src/gustavson.cpp
  src/stats.cpp
  src/sysinfo.cpp)
target_include_directories(spgemm PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_compile_features(spgemm PUBLIC cxx_std_17)
target_compile_definitions(spgemm PRIVATE
  SPGEMM_GIT_SHA="${SPGEMM_GIT_SHA}"
  SPGEMM_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

# Floating point: forbid fused multiply-add contraction so that a*b+c is rounded
# twice, exactly like scipy's reference loop on x86.  Without this, clang on
# Apple Silicon fuses by default and real-valued results could differ in the last bit.
target_compile_options(spgemm PUBLIC -ffp-contract=off)
target_compile_options(spgemm PRIVATE -Wall -Wextra -Wpedantic)
if(SPGEMM_WERROR)
  target_compile_options(spgemm PRIVATE -Werror)
endif()
if(SPGEMM_NATIVE)
  target_compile_options(spgemm PUBLIC -march=native)
endif()
find_package(Threads REQUIRED)
target_link_libraries(spgemm PUBLIC Threads::Threads)

# ---- benchmark apps --------------------------------------------------------------
if(SPGEMM_BUILD_APPS)
  add_executable(bench_stage1 apps/bench_stage1.cpp)
  target_link_libraries(bench_stage1 PRIVATE spgemm)
  target_compile_options(bench_stage1 PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---- tests ---------------------------------------------------------------------------
if(SPGEMM_BUILD_TESTS)
  include(FetchContent)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)

  enable_testing()
  add_executable(spgemm_tests
    tests/test_csr.cpp
    tests/test_mtx_io.cpp
    tests/test_gustavson.cpp
    tests/test_stats.cpp
    tests/test_scipy_reference.cpp)
  target_link_libraries(spgemm_tests PRIVATE spgemm GTest::gtest_main)
  target_compile_definitions(spgemm_tests PRIVATE
    SPGEMM_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
  include(GoogleTest)
  gtest_discover_tests(spgemm_tests)
endif()
