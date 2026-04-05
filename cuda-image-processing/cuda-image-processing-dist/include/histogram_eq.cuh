/**
 * histogram_eq.cuh  —  Custom CUDA Histogram Equalization Kernel
 * ==============================================================
 * Implements full histogram equalization entirely on the GPU using:
 *   - Phase 1: Parallel histogram accumulation (atomicAdd, shared memory)
 *   - Phase 2: Prefix-sum CDF (single-block reduction)
 *   - Phase 3: Pixel remapping (one thread per pixel)
 *
 * Design decisions:
 *   - Shared memory histogram (256 bins × 4 bytes = 1 KB) — fits in L1
 *   - Atomic operations only within a block, then global reduce to avoid
 *     serialization across the entire image
 *   - Separate kernel launches keep occupancy high on each phase
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// ── Phase 1: build per-block histogram ───────────────────────────────────────
__global__ void kernel_histogram(
    const uint8_t* __restrict__ src,
    int            width,
    int            height,
    int            step,          // row stride in bytes
    unsigned int*  global_hist)   // 256-element global accumulator
{
    __shared__ unsigned int s_hist[256];

    // Initialise shared histogram
    if (threadIdx.x < 256) s_hist[threadIdx.x] = 0u;
    __syncthreads();

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        uint8_t val = src[y * step + x];
        atomicAdd(&s_hist[val], 1u);
    }
    __syncthreads();

    // Accumulate shared histogram into global (one thread per bin)
    if (threadIdx.x < 256 && threadIdx.y == 0)
        atomicAdd(&global_hist[threadIdx.x], s_hist[threadIdx.x]);
}

// ── Phase 2: compute CDF and build look-up table (single-block) ──────────────
__global__ void kernel_build_lut(
    const unsigned int* global_hist,
    uint8_t*            lut,         // [256] remapping table
    int                 total_pixels)
{
    __shared__ unsigned int cdf[256];

    int tid = threadIdx.x;  // launched with 256 threads, 1 block

    // Load histogram into shared memory
    cdf[tid] = global_hist[tid];
    __syncthreads();

    // Inclusive prefix sum (Hillis–Steele, O(log n) steps)
    for (int stride = 1; stride < 256; stride <<= 1) {
        unsigned int val = (tid >= stride) ? cdf[tid - stride] : 0u;
        __syncthreads();
        cdf[tid] += val;
        __syncthreads();
    }

    // Find CDF minimum (first non-zero entry)
    __shared__ unsigned int cdf_min;
    if (tid == 0) {
        cdf_min = 0;
        for (int i = 0; i < 256; ++i) {
            if (global_hist[i] > 0) { cdf_min = cdf[i]; break; }
        }
    }
    __syncthreads();

    // Histogram equalization formula:
    //   lut[v] = round( (cdf[v] - cdf_min) / (N - cdf_min) * 255 )
    float denom = float(total_pixels - cdf_min);
    if (denom < 1.f) denom = 1.f;
    lut[tid] = (uint8_t)min(255.f,
                    roundf(float(cdf[tid] - cdf_min) / denom * 255.f));
}

// ── Phase 3: apply LUT pixel-wise ────────────────────────────────────────────
__global__ void kernel_apply_lut(
    const uint8_t* __restrict__ src,
    uint8_t*       __restrict__ dst,
    int            width,
    int            height,
    int            src_step,
    int            dst_step,
    const uint8_t* __restrict__ lut)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        dst[y * dst_step + x] = lut[src[y * src_step + x]];
    }
}

// ── Host-callable launcher ────────────────────────────────────────────────────
inline void launch_histeq(
    const uint8_t* d_src,
    uint8_t*       d_dst,
    int            width,
    int            height,
    int            src_step,
    int            dst_step,
    cudaStream_t   stream)
{
    const int total_pixels = width * height;

    // Allocate GPU temporaries
    unsigned int* d_hist;
    uint8_t*      d_lut;
    cudaMalloc(&d_hist, 256 * sizeof(unsigned int));
    cudaMalloc(&d_lut,  256 * sizeof(uint8_t));
    cudaMemsetAsync(d_hist, 0, 256 * sizeof(unsigned int), stream);

    // Phase 1 — histogram (16×16 thread blocks)
    dim3 block1(16, 16);
    dim3 grid1((width  + 15) / 16,
               (height + 15) / 16);
    kernel_histogram<<<grid1, block1, 0, stream>>>(
        d_src, width, height, src_step, d_hist);

    // Phase 2 — LUT (single block of 256 threads)
    kernel_build_lut<<<1, 256, 0, stream>>>(d_hist, d_lut, total_pixels);

    // Phase 3 — apply LUT
    kernel_apply_lut<<<grid1, block1, 0, stream>>>(
        d_src, d_dst, width, height, src_step, dst_step, d_lut);

    cudaFree(d_hist);
    cudaFree(d_lut);
}
