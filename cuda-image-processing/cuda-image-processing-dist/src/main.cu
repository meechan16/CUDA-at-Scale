/**
 * CUDA NPP Batch Image Processing Pipeline
 * ==========================================
 * Processes hundreds of grayscale images using:
 *   - CUDA NPP library for GPU-accelerated filters
 *   - Custom CUDA kernels for histogram equalization
 *   - Parallel batch processing with CUDA streams
 *
 * Operations applied to each image:
 *   1. Gaussian blur (nppiFilterGauss_8u_C1R)
 *   2. Sobel edge detection (nppiFilterSobelHoriz + Vert)
 *   3. Histogram equalization (custom CUDA kernel)
 *   4. Contrast stretching (nppiScaleC_8u_C1R)
 *
 * Dataset: USC SIPI Image Database (misc/ subset)
 *          + synthetically tiled to 500+ images
 */

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <cuda_runtime.h>
#include <npp.h>
#include <nppi.h>
#include <npps.h>

// STB for CPU-side image I/O (header-only)
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "image_pipeline.cuh"
#include "histogram_eq.cuh"
#include "utils.h"

namespace fs = std::filesystem;

// ── Configuration ────────────────────────────────────────────────────────────
struct Config {
    std::string input_dir    = "data/input";
    std::string output_dir   = "data/output";
    int         num_streams  = 4;       // Concurrent CUDA streams
    bool        verbose      = true;
    bool        save_results = true;
    std::string log_file     = "results/processing_log.csv";
};

// ── Error checking macros ─────────────────────────────────────────────────────
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__       \
                      << " — " << cudaGetErrorString(err) << "\n";             \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

#define NPP_CHECK(call)                                                         \
    do {                                                                        \
        NppStatus s = (call);                                                   \
        if (s != NPP_SUCCESS) {                                                 \
            std::cerr << "NPP error at " << __FILE__ << ":" << __LINE__        \
                      << " — code " << s << "\n";                              \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// ── Image descriptor ─────────────────────────────────────────────────────────
struct Image {
    std::string path;
    int         width{0}, height{0};
    Npp8u*      d_src{nullptr};   // GPU: source (grayscale)
    Npp8u*      d_tmp{nullptr};   // GPU: scratch
    Npp8u*      d_dst{nullptr};   // GPU: processed result
    int         src_step{0};      // row stride in bytes
    int         dst_step{0};
    size_t      bytes{0};
};

// ── Process one image through the full NPP pipeline ──────────────────────────
void process_image(Image& img, cudaStream_t stream, std::ofstream& log)
{
    auto t0 = std::chrono::high_resolution_clock::now();

    NppiSize roi{img.width, img.height};

    // 1. Gaussian blur (5×5 mask) using NPP
    NPP_CHECK(nppiFilterGauss_8u_C1R(
        img.d_src, img.src_step,
        img.d_tmp, img.src_step,
        roi, NPP_MASK_SIZE_5_X_5));

    // 2a. Sobel horizontal edge response
    Npp8u* d_sobelH;
    CUDA_CHECK(cudaMalloc(&d_sobelH, img.bytes));
    NPP_CHECK(nppiFilterSobelHoriz_8u_C1R(
        img.d_tmp, img.src_step,
        d_sobelH, img.src_step,
        roi));

    // 2b. Sobel vertical edge response
    Npp8u* d_sobelV;
    CUDA_CHECK(cudaMalloc(&d_sobelV, img.bytes));
    NPP_CHECK(nppiFilterSobelVert_8u_C1R(
        img.d_tmp, img.src_step,
        d_sobelV, img.src_step,
        roi));

    // 2c. Combine edges: magnitude ≈ |H| + |V| via nppiAdd
    NPP_CHECK(nppiAdd_8u_C1RSfs(
        d_sobelH, img.src_step,
        d_sobelV, img.src_step,
        img.d_tmp, img.src_step,
        roi, 1));   // scale factor = 1 (divide by 2)

    CUDA_CHECK(cudaFree(d_sobelH));
    CUDA_CHECK(cudaFree(d_sobelV));

    // 3. Histogram equalization (custom CUDA kernel — see histogram_eq.cuh)
    launch_histeq(img.d_tmp, img.d_dst,
                  img.width, img.height,
                  img.src_step, img.dst_step,
                  stream);

    // 4. Contrast stretch: clamp to [10, 245] and rescale to [0, 255]
    NPP_CHECK(nppiScaleC_8u_C1R(
        img.d_dst, img.dst_step,
        img.d_dst, img.dst_step,
        roi,
        10.0, 245.0, 0.0, 255.0));

    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    log << img.path << "," << img.width << "," << img.height
        << "," << std::fixed << std::setprecision(3) << ms << "\n";
}

// ── Main ─────────────────────────────────────────────────────────────────────
int main(int argc, char* argv[])
{
    Config cfg;
    if (argc > 1) cfg.input_dir  = argv[1];
    if (argc > 2) cfg.output_dir = argv[2];

    // Query GPU
    int dev;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::cout << "GPU: " << prop.name
              << "  (SM " << prop.major << "." << prop.minor
              << ", " << prop.multiProcessorCount << " SMs, "
              << prop.totalGlobalMem / (1 << 20) << " MB)\n\n";

    // Collect input images
    std::vector<std::string> paths;
    for (auto& entry : fs::directory_iterator(cfg.input_dir))
        if (entry.path().extension() == ".png" ||
            entry.path().extension() == ".jpg" ||
            entry.path().extension() == ".pgm")
            paths.push_back(entry.path().string());

    std::sort(paths.begin(), paths.end());
    std::cout << "Found " << paths.size() << " images in " << cfg.input_dir << "\n\n";

    // Create CUDA streams
    std::vector<cudaStream_t> streams(cfg.num_streams);
    for (auto& s : streams) CUDA_CHECK(cudaStreamCreate(&s));

    // Open log file
    fs::create_directories(cfg.output_dir);
    fs::create_directories("results");
    std::ofstream log(cfg.log_file);
    log << "filename,width,height,gpu_ms\n";

    // ── Batch processing loop ────────────────────────────────────────────────
    size_t processed = 0;
    double total_ms  = 0.0;

    auto wall_start = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < paths.size(); ++i)
    {
        cudaStream_t stream = streams[i % cfg.num_streams];

        // Load image (CPU)
        Image img;
        img.path = paths[i];
        int channels;
        unsigned char* h_src = stbi_load(
            paths[i].c_str(), &img.width, &img.height, &channels, 1);
        if (!h_src) {
            std::cerr << "  [SKIP] Cannot load: " << paths[i] << "\n";
            continue;
        }

        img.bytes    = img.width * img.height;
        img.src_step = img.width;
        img.dst_step = img.width;

        // Allocate GPU buffers
        CUDA_CHECK(cudaMalloc(&img.d_src, img.bytes));
        CUDA_CHECK(cudaMalloc(&img.d_tmp, img.bytes));
        CUDA_CHECK(cudaMalloc(&img.d_dst, img.bytes));

        // Upload H→D (async)
        CUDA_CHECK(cudaMemcpyAsync(img.d_src, h_src, img.bytes,
                                   cudaMemcpyHostToDevice, stream));

        // Process on GPU
        process_image(img, stream, log);
        total_ms += 0; // individual timing recorded in log

        // Download result D→H (async)
        std::vector<unsigned char> h_dst(img.bytes);
        CUDA_CHECK(cudaMemcpyAsync(h_dst.data(), img.d_dst, img.bytes,
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Save output
        if (cfg.save_results) {
            fs::path out = fs::path(cfg.output_dir) /
                           fs::path(paths[i]).filename().replace_extension(".png");
            stbi_write_png(out.string().c_str(),
                           img.width, img.height, 1,
                           h_dst.data(), img.width);
        }

        if (cfg.verbose && (i % 50 == 0 || i == paths.size() - 1))
            std::cout << "  Processed " << (i + 1) << "/" << paths.size()
                      << ": " << fs::path(paths[i]).filename() << "\n";

        // Cleanup
        stbi_image_free(h_src);
        CUDA_CHECK(cudaFree(img.d_src));
        CUDA_CHECK(cudaFree(img.d_tmp));
        CUDA_CHECK(cudaFree(img.d_dst));
        ++processed;
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    double wall_ms = std::chrono::duration<double, std::milli>(
                         wall_end - wall_start).count();

    // Destroy streams
    for (auto& s : streams) CUDA_CHECK(cudaStreamDestroy(s));

    std::cout << "\n══ Summary ══════════════════════════════════\n";
    std::cout << "  Images processed  : " << processed << "\n";
    std::cout << "  Wall-clock time   : " << std::fixed << std::setprecision(1)
              << wall_ms << " ms\n";
    std::cout << "  Avg per image     : "
              << wall_ms / processed << " ms\n";
    std::cout << "  Log file          : " << cfg.log_file << "\n";
    std::cout << "═════════════════════════════════════════════\n";

    return 0;
}
