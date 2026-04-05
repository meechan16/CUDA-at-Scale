/**
 * image_pipeline.cuh  —  GPU Image Processing Pipeline Declarations
 * =================================================================
 * Wraps NPP (NVIDIA Performance Primitives) calls and exposes a clean
 * interface for the batch processing loop in main.cu.
 *
 * NPP functions used:
 *   nppiFilterGauss_8u_C1R      — Gaussian smoothing (removes noise)
 *   nppiFilterSobelHoriz_8u_C1R — Horizontal Sobel edge response
 *   nppiFilterSobelVert_8u_C1R  — Vertical Sobel edge response
 *   nppiAdd_8u_C1RSfs           — Pixel-wise addition (merge edges)
 *   nppiScaleC_8u_C1R           — Affine intensity rescaling
 *   nppiMean_8u_C1R             — Image mean (for logging/QA)
 */

#pragma once

#include <npp.h>
#include <nppi.h>
#include <cstdint>
#include <string>

// ── Pipeline stage timers (recorded per image into results CSV) ───────────────
struct StageTimings {
    float gaussian_ms;
    float sobel_ms;
    float histeq_ms;
    float stretch_ms;
};

// ── Apply Gaussian blur (NPP) ─────────────────────────────────────────────────
inline NppStatus apply_gaussian(
    const Npp8u* d_src, int src_step,
    Npp8u*       d_dst, int dst_step,
    NppiSize     roi,
    NppiMaskSize mask = NPP_MASK_SIZE_5_X_5)
{
    return nppiFilterGauss_8u_C1R(
        d_src, src_step,
        d_dst, dst_step,
        roi, mask);
}

// ── Compute Sobel magnitude (NPP) ─────────────────────────────────────────────
// Stores |∂I/∂x| + |∂I/∂y| (scaled by ½) into d_dst.
inline NppStatus apply_sobel(
    const Npp8u* d_src, int src_step,
    Npp8u* d_horiz,    Npp8u* d_vert,
    Npp8u*       d_dst, int dst_step,
    NppiSize     roi)
{
    NppStatus s;
    s = nppiFilterSobelHoriz_8u_C1R(d_src, src_step, d_horiz, dst_step, roi);
    if (s != NPP_SUCCESS) return s;
    s = nppiFilterSobelVert_8u_C1R(d_src, src_step, d_vert,  dst_step, roi);
    if (s != NPP_SUCCESS) return s;
    // Add magnitudes (scale factor 1 → divide result by 2 to prevent overflow)
    return nppiAdd_8u_C1RSfs(d_horiz, dst_step, d_vert, dst_step,
                             d_dst,   dst_step, roi, 1);
}

// ── Affine contrast stretch (NPP) ─────────────────────────────────────────────
// Maps pixel values from [low, high] → [0, 255].
inline NppStatus apply_contrast_stretch(
    const Npp8u* d_src, int src_step,
    Npp8u*       d_dst, int dst_step,
    NppiSize     roi,
    double low = 10.0, double high = 245.0)
{
    return nppiScaleC_8u_C1R(
        d_src, src_step,
        d_dst, dst_step,
        roi,
        low, high, 0.0, 255.0);
}

// ── Compute image mean using NPP scratch buffer ────────────────────────────────
inline double compute_mean(const Npp8u* d_src, int step, NppiSize roi)
{
    // Allocate scratch buffer required by nppiMean
    int     scratch_size = 0;
    nppiMeanGetBufferHostSize_8u_C1R(roi, &scratch_size);
    Npp8u*  d_scratch;
    cudaMalloc(&d_scratch, scratch_size);

    Npp64f mean = 0.0;
    nppiMean_8u_C1R(d_src, step, roi, d_scratch, &mean);

    cudaFree(d_scratch);
    return double(mean);
}
