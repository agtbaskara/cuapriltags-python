# Builds cuapriltags/_cuapriltags.*.so (run through `pip install .`, see pyproject.toml):
#   src/_cuapriltags.cpp (host C++ only, no nvcc)
#   + NVIDIA's libcuapriltags.a, downloaded at configure time
#   + the static CUDA runtime, so at runtime only the NVIDIA driver is needed
# Option: -DCUAPRILTAGS_LIBRARY=/path/libcuapriltags.a to use a local copy.

cmake_minimum_required(VERSION 3.18)
project(cuapriltags LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)

# --- pybind11 (a build requirement, see pyproject.toml) ---------------------------
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
endif()

# --- CUDA: cuda_runtime_api.h and libcudart_static.a ---------------------------------
# Looked up directly, because FindCUDAToolkit requires nvcc, which is not needed here.
# Search order:
#   1. CUDA_PATH (environment or -D)
#   2. /usr/local/cuda (also JetPack's location)
#   3. NVIDIA's pip wheels nvidia-cuda-runtime and nvidia-cuda-crt (nvidia/cu13), which
#      `uv sync` puts in its build environment on x86_64 (see [tool.uv] in pyproject.toml)
set(CUDA_PATH "$ENV{CUDA_PATH}" CACHE PATH "CUDA toolkit directory (default: /usr/local/cuda)")
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import os, sys\nprint('|'.join(os.path.join(p, 'nvidia', 'cu13') for p in sys.path if os.path.isdir(os.path.join(p, 'nvidia', 'cu13'))))"
  OUTPUT_VARIABLE CUDA_WHEEL_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE)
string(REPLACE "|" ";" CUDA_WHEEL_DIRS "${CUDA_WHEEL_DIRS}")
set(CUDA_HINTS ${CUDA_PATH} /usr/local/cuda ${CUDA_WHEEL_DIRS})
# Search again on every configure: a cached result may point into a deleted temporary
# build environment, or CUDA_PATH may have changed.
unset(CUDA_INCLUDE_DIR CACHE)
unset(CUDART_STATIC_LIBRARY CACHE)
find_path(CUDA_INCLUDE_DIR cuda_runtime_api.h HINTS ${CUDA_HINTS} PATH_SUFFIXES include)
find_library(CUDART_STATIC_LIBRARY cudart_static HINTS ${CUDA_HINTS} PATH_SUFFIXES lib64 lib)
if(NOT CUDA_INCLUDE_DIR OR NOT CUDART_STATIC_LIBRARY)
  message(FATAL_ERROR "CUDA toolkit not found (need cuda_runtime_api.h and libcudart_static.a). "
                      "Install CUDA, or pass its directory with CUDA_PATH=/path/to/cuda.")
endif()
# CUDA version from the header: CUDART_VERSION is major*1000 + minor*10.
file(STRINGS "${CUDA_INCLUDE_DIR}/cuda_runtime_api.h" CUDART_VERSION_LINE REGEX "^#define CUDART_VERSION +[0-9]+")
string(REGEX MATCH "[0-9]+$" CUDART_VERSION "${CUDART_VERSION_LINE}")
math(EXPR CUDA_MAJOR "${CUDART_VERSION} / 1000")
math(EXPR CUDA_MINOR "(${CUDART_VERSION} % 1000) / 10")
find_package(Threads REQUIRED)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
  set(CUAPRILTAGS_ARCH x86_64)
  set(MIN_CUDA_MAJOR 12)   # NVIDIA's x86 library was built with CUDA 12.6
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(CUAPRILTAGS_ARCH aarch64)
  set(MIN_CUDA_MAJOR 11)   # JetPack 5 (CUDA 11.4) and newer
else()
  message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()
if(CUDA_MAJOR LESS MIN_CUDA_MAJOR)
  message(FATAL_ERROR "CUDA ${CUDA_MAJOR}.${CUDA_MINOR} found, need ${MIN_CUDA_MAJOR} or newer on ${CUAPRILTAGS_ARCH}")
endif()
message(STATUS "CUDA ${CUDA_MAJOR}.${CUDA_MINOR}: ${CUDART_STATIC_LIBRARY}")

# --- NVIDIA's cuAprilTags library ----------------------------------------------------
# Downloaded from github.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros at a pinned commit and
# checked against a known SHA-256. These files belong to NVIDIA: the library is under
# the NVIDIA Isaac ROS Software License (installed next to the module as
# NVIDIA_LICENSE), the header under Apache-2.0.
set(NITROS_COMMIT 94ada8a17231ec3d333664fc1320faa5e4bd1b7b)  # release-5.1, cuapriltags_vendor 5.1.0
set(NITROS_RAW "https://raw.githubusercontent.com/NVIDIA-ISAAC-ROS/isaac_ros_nitros/${NITROS_COMMIT}")
set(NITROS_LFS "https://media.githubusercontent.com/media/NVIDIA-ISAAC-ROS/isaac_ros_nitros/${NITROS_COMMIT}")

if(CUAPRILTAGS_ARCH STREQUAL "x86_64")
  set(LIB_DIR lib_x86_64_cuda_12_6)
  set(LIB_SHA256 a7f32f58782de61dd23e507fe6ce5a907379498deec505669fe339ecd4facba7)
elseif(CUDA_MAJOR LESS 12)
  set(LIB_DIR lib_aarch64_jetpack51)   # JetPack 5, built with CUDA 11.4
  set(LIB_SHA256 6b5d37afc13c72913bd96d576ae876ba2d4fe16bb1d0807fe4087f2995e69956)
else()
  set(LIB_DIR lib_aarch64_jetpack61)   # JetPack 6 and 7 (NVIDIA uses it for both)
  set(LIB_SHA256 e67298e8ee52d6253cd702f4c55b3727bea177f57236aa23797bde50d74dfc24)
endif()

set(NVIDIA_DIR "${CMAKE_BINARY_DIR}/nvidia")

function(download url dest sha256)
  if(EXISTS "${dest}")
    file(SHA256 "${dest}" have)
    if(have STREQUAL sha256)
      return()
    endif()
  endif()
  message(STATUS "Downloading ${url}")
  file(DOWNLOAD "${url}" "${dest}" EXPECTED_HASH SHA256=${sha256} TLS_VERIFY ON STATUS status)
  list(GET status 0 code)
  if(NOT code EQUAL 0)
    message(FATAL_ERROR "Download failed: ${status}")
  endif()
endfunction()

download("${NITROS_RAW}/cuapriltags_vendor/cuapriltags/cuAprilTags.h" "${NVIDIA_DIR}/include/cuAprilTags.h"
         ce9a9bc04df19821448c50313e10d060a4926ff2c246fb82d4a6c277cf92c699)
download("${NITROS_RAW}/LICENSE" "${NVIDIA_DIR}/LICENSE"
         d3ae3fd96db12c049c7a2293d8da8f5acf762790c5b07b4f0a5345e60b84098d)
if(CUAPRILTAGS_LIBRARY)
  message(STATUS "cuAprilTags library: ${CUAPRILTAGS_LIBRARY} (local)")
else()
  set(CUAPRILTAGS_LIBRARY "${NVIDIA_DIR}/${LIB_DIR}/libcuapriltags.a")
  download("${NITROS_LFS}/cuapriltags_vendor/${LIB_DIR}/libcuapriltags.a" "${CUAPRILTAGS_LIBRARY}" ${LIB_SHA256})
  message(STATUS "cuAprilTags library: ${LIB_DIR}")
endif()

# --- The extension module ------------------------------------------------------------
pybind11_add_module(_cuapriltags src/_cuapriltags.cpp)
target_include_directories(_cuapriltags PRIVATE "${NVIDIA_DIR}/include" "${CUDA_INCLUDE_DIR}")
# The static CUDA runtime needs pthread, dl and rt, as nvcc links by default.
target_link_libraries(_cuapriltags PRIVATE "${CUAPRILTAGS_LIBRARY}" "${CUDART_STATIC_LIBRARY}"
                      Threads::Threads ${CMAKE_DL_LIBS} rt)

install(TARGETS _cuapriltags LIBRARY DESTINATION cuapriltags)
# The module contains NVIDIA's library, so ship NVIDIA's licence with it.
install(FILES "${NVIDIA_DIR}/LICENSE" DESTINATION cuapriltags RENAME NVIDIA_LICENSE)
