cmake_minimum_required(VERSION 3.18)
project(CudaImageProcessing LANGUAGES CXX CUDA)

# ── C++ / CUDA standards ──────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD  17)
set(CMAKE_CUDA_STANDARD 17)

# Generate code for the target GPU (adjust for your hardware)
# sm_75 = Turing (T4, RTX 2080)   sm_80 = Ampere (A100)   sm_86 = RTX 3090
set(CMAKE_CUDA_ARCHITECTURES 75 80 86)

# ── Find CUDA packages ────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)

# NPP libraries needed:
#   nppc   — NPP core
#   nppif  — image filtering (Gaussian, Sobel, etc.)
#   nppial — image algebra  (Add, Scale, etc.)
#   nppist — image statistics (Mean, etc.)
find_library(NPP_CORE   nppic  HINTS ${CUDAToolkit_LIBRARY_DIR})
find_library(NPP_FILTER nppifilter HINTS ${CUDAToolkit_LIBRARY_DIR}
             NAMES nppif)
find_library(NPP_ARITH  nppial HINTS ${CUDAToolkit_LIBRARY_DIR})
find_library(NPP_STAT   nppist HINTS ${CUDAToolkit_LIBRARY_DIR})
find_library(NPP_COMM   nppc   HINTS ${CUDAToolkit_LIBRARY_DIR})

# ── Sources ───────────────────────────────────────────────────────────────────
add_executable(cuda_image_proc
    src/main.cu
)

target_include_directories(cuda_image_proc PRIVATE
    include
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cuda_image_proc PRIVATE
    CUDA::cudart
    ${NPP_COMM}
    ${NPP_FILTER}
    ${NPP_ARITH}
    ${NPP_STAT}
)

# ── Compiler flags ────────────────────────────────────────────────────────────
target_compile_options(cuda_image_proc PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        --ptxas-options=-v
        -lineinfo
        -Xcompiler -Wall
    >
    $<$<COMPILE_LANGUAGE:CXX>:
        -O3 -Wall -Wextra
    >
)

# Separate compilation — allows .cuh files with __device__ code across TUs
set_property(TARGET cuda_image_proc PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# ── Install / output ──────────────────────────────────────────────────────────
install(TARGETS cuda_image_proc DESTINATION bin)

message(STATUS "CUDA Toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
