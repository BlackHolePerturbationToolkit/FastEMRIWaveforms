# ====================================
# == FEW project base configuration ==
# ====================================

# ---- CMake related definitions ----
cmake_minimum_required(VERSION 3.23...3.31)

# ---- Main project definition ----
project(fastemriwaveforms VERSION ${SKBUILD_PROJECT_VERSION} LANGUAGES CXX)

# ---- Find required dependencies ----
find_package(Python COMPONENTS Interpreter Development.Module NumPy REQUIRED)

# ---- Define project specific options ----

# FEW_WITH_GPU controls the activation of both GPU and CPU backend compilations.
# Its allowed values are:
#
# * AUTO: enable CPU backend, and enable GPU backend if CUDA toolchain is found
#   in environment, otherwise disable it
# * ON: enable CPU backend, and enable GPU backend, fail if CUDA toolchain is
#   not available
# * OFF: enable CPU backend and disable GPU backend
# * ONLY: disable CPU backend and enable GPU backend (used in plugin wheel build
#   process)
# * BARE: disable both CPU and GPU backends
set(FEW_WITH_GPU "AUTO" CACHE STRING "Whether to compile GPU backend")
set_property(CACHE FEW_WITH_GPU PROPERTY STRINGS "AUTO" "ON" "OFF" "ONLY"
                                         "BARE")

# FEW_CUDA_ARCH will be passed as the CUDA_ARCHITECTURES property for the CUDA
# backend if it is compiled. See the documentation of CUDA_ARCHITECTURES:
# https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html
set(FEW_CUDA_ARCH "native"
    CACHE STRING "CUDA Architecture targetted for FEW compilation (see doc of \
          CMAKE_CUDA_ARCHITECTURES).")

set(FEW_MARCH "native"
    CACHE STRING "Value of the -march compiler option if supported by compiler")

# FEW_WITH_METAL controls the compilation of the Apple Metal backend, which runs
# the time-domain mode summation on the GPU of Apple Silicon Macs and uses the
# CPU backend for everything else. It defaults to ON on Apple Silicon and to
# OFF elsewhere, and requires the CPU backend.
set(_FEW_APPLE_SILICON OFF)
if(APPLE)
  if(CMAKE_OSX_ARCHITECTURES)
    if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64")
      set(_FEW_APPLE_SILICON ON)
    endif()
  elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    set(_FEW_APPLE_SILICON ON)
  endif()
endif()
option(FEW_WITH_METAL "Whether to compile the Apple Metal backend"
       ${_FEW_APPLE_SILICON})

# FEW_WARNINGS_AS_ERRORS compiles the hand-written sources of the backends with
# -Wall and makes their warnings fail the build (see apply_warnings_as_errors in
# src/few/cutils/CMakeLists.txt). Used in CI to guard against regressions.
option(FEW_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)

# ---- Phony target for project specific properties ----
add_library(fastemriwaveforms INTERFACE)

# ---- Enable building the CPU version of backends by default ----
set_target_properties(fastemriwaveforms PROPERTIES WITH_CPU ON)

# ---- Test whether the FEW_MARCH option is supported by CXX compiler ----
include(CheckCXXCompilerFlag)
set(FEW_MARCH_CXX_OPT "-march=${FEW_MARCH}")
check_cxx_compiler_flag("${FEW_MARCH_CXX_OPT}" CXX_COMPILER_SUPPORTS_FEW_MARCH)
if(CXX_COMPILER_SUPPORTS_FEW_MARCH)
  set_property(TARGET fastemriwaveforms PROPERTY CXX_MARCH
                                                 "${FEW_MARCH_CXX_OPT}")
  message(STATUS "The CXX compiler supports option '${FEW_MARCH_CXX_OPT}'.")
else()
  message(
    WARNING "The CXX compiler does not support option '${FEW_MARCH_CXX_OPT}'. \
      It will be ignored.")
endif()

# ---- Optionnally check if GPU is supported ----
if(FEW_WITH_GPU STREQUAL "AUTO")
  if(DEFINED ENV{READTHEDOCS})
    message(
      STATUS
        "FEW GPU backend generation is disabled in ReadTheDocs build context.")
    set(FEW_WITH_GPU "OFF")
  endif()
endif()
if(FEW_WITH_GPU STREQUAL "AUTO")
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    find_package(CUDAToolkit)
  endif()
  if(CMAKE_CUDA_COMPILER AND CUDAToolkit_FOUND)
    message(
      STATUS
        "FEW GPU support was set to AUTO and will be turned ON as CUDA and \
        CUDA Toolkit are available with CUDA version \
        ${CUDAToolkit_VERSION_MAJOR}.")
    set_target_properties(fastemriwaveforms PROPERTIES WITH_GPU ON)
  else()
    message(
      STATUS
        "FEW GPU support was set to AUTO and will be turned OFF as CUDA and \
        CUDA Toolkit are not found (CMAKE_CUDA_COMPILER:${CMAKE_CUDA_COMPILER} \
        CUDAToolkit_FOUND:${CUDAToolkit_FOUND}).")
    set_target_properties(fastemriwaveforms PROPERTIES WITH_GPU OFF)
  endif()
elseif(FEW_WITH_GPU STREQUAL "ONLY")
  message(
    STATUS
      "FEW GPU support is set to ON and CPU support is set to OFF (use only to \
      build a standalone plugin).")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_GPU ON)
  set_target_properties(fastemriwaveforms PROPERTIES WITH_CPU OFF)
elseif(FEW_WITH_GPU STREQUAL "BARE")
  message(STATUS "FEW GPU and CPU support are disabled (use only to build a \
      non-functional pure-python release).")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_GPU OFF)
  set_target_properties(fastemriwaveforms PROPERTIES WITH_CPU OFF)
else()
  message(STATUS "FEW GPU support is set to ${FEW_WITH_GPU}.")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_GPU ${FEW_WITH_GPU})
endif()

# ---- Handle GPU support ----
get_target_property(_FEW_WITH_GPU fastemriwaveforms WITH_GPU)
if(_FEW_WITH_GPU)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

# ---- Handle Metal support ----
get_target_property(_FEW_WITH_CPU_FOR_METAL fastemriwaveforms WITH_CPU)
if(FEW_WITH_METAL AND DEFINED ENV{READTHEDOCS})
  message(
    STATUS
      "FEW Metal backend generation is disabled in ReadTheDocs build context.")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_METAL OFF)
elseif(FEW_WITH_METAL AND NOT _FEW_APPLE_SILICON)
  message(FATAL_ERROR "FEW_WITH_METAL=ON requires an Apple Silicon Mac.")
elseif(FEW_WITH_METAL AND NOT _FEW_WITH_CPU_FOR_METAL)
  message(
    STATUS "FEW Metal backend is disabled as the CPU backend is not compiled.")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_METAL OFF)
elseif(FEW_WITH_METAL)
  message(STATUS "FEW Metal backend is enabled.")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_METAL ON)
  enable_language(OBJCXX)
else()
  message(STATUS "FEW Metal backend is disabled.")
  set_target_properties(fastemriwaveforms PROPERTIES WITH_METAL OFF)
endif()

# ---- Include sources ----
add_subdirectory(src)

# ---- Let CMake handle copying CITATION.cff into wheel ----
if(SKBUILD_STATE STREQUAL "sdist" OR SKBUILD_STATE STREQUAL "wheel")
  if(_FEW_WITH_CPU)
    # A bare install does not need to embed CITATION.cff
    install(FILES CITATION.cff DESTINATION few)
  endif()
endif()
