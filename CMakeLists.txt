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
  src/histogram.cpp
  src/parallel.cpp
  src/pipeline.cpp
  src/loadgen.cpp
  src/kernel.cpp
  src/queue.cpp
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

  add_executable(bench_concurrency apps/bench_concurrency.cpp)
  target_link_libraries(bench_concurrency PRIVATE spgemm)
  target_compile_options(bench_concurrency PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(spgemm_bench apps/bench.cpp)
  target_link_libraries(spgemm_bench PRIVATE spgemm)
  target_compile_options(spgemm_bench PRIVATE -Wall -Wextra -Wpedantic)

  # Stage 8 baseline: ratio against Eigen's sparse product on identical inputs
  # and hardware.  Optional - if Eigen is not installed the baseline is simply
  # reported as not measured, never estimated.
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(NOT Eigen3_FOUND AND EXISTS /usr/include/eigen3/Eigen/Sparse)
    add_library(eigen_fallback INTERFACE)
    target_include_directories(eigen_fallback INTERFACE /usr/include/eigen3)
    set(SPGEMM_EIGEN_TARGET eigen_fallback)
  elseif(Eigen3_FOUND)
    set(SPGEMM_EIGEN_TARGET Eigen3::Eigen)
  endif()
  if(SPGEMM_EIGEN_TARGET)
    add_executable(bench_eigen apps/bench_eigen.cpp)
    target_link_libraries(bench_eigen PRIVATE spgemm ${SPGEMM_EIGEN_TARGET})
    target_compile_options(bench_eigen PRIVATE -Wall -Wextra)
    message(STATUS "Eigen baseline: enabled")
  else()
    message(STATUS "Eigen baseline: DISABLED (Eigen3 not found)")
  endif()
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
    tests/test_scipy_reference.cpp
    tests/test_histogram.cpp
    tests/test_kernel_variants.cpp
    tests/test_parallel.cpp
    tests/test_pipeline.cpp)
  target_link_libraries(spgemm_tests PRIVATE spgemm GTest::gtest_main)
  target_compile_definitions(spgemm_tests PRIVATE
    SPGEMM_TEST_DATA_DIR="${CMAKE_SOURCE_DIR}/tests/data")
  include(GoogleTest)
  gtest_discover_tests(spgemm_tests)
endif()
