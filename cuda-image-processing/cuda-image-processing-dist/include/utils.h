/**
 * utils.h  —  Utility helpers for the image processing pipeline
 */

#pragma once

#include <string>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <iostream>
#include <chrono>

namespace fs = std::filesystem;

// Collect all image paths from a directory (recursively)
inline std::vector<std::string> collect_images(const std::string& dir,
                                                bool recursive = false)
{
    std::vector<std::string> paths;
    auto collect = [&](const fs::path& p) {
        auto ext = p.extension().string();
        // Convert to lowercase for comparison
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (ext == ".png" || ext == ".jpg" ||
            ext == ".jpeg" || ext == ".pgm" || ext == ".bmp")
            paths.push_back(p.string());
    };

    if (recursive) {
        for (auto& e : fs::recursive_directory_iterator(dir)) collect(e.path());
    } else {
        for (auto& e : fs::directory_iterator(dir))           collect(e.path());
    }

    std::sort(paths.begin(), paths.end());
    return paths;
}

// Simple wall-clock timer
struct Timer {
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point t0 = Clock::now();

    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(
                   Clock::now() - t0).count();
    }
    void reset() { t0 = Clock::now(); }
};

// Progress bar helper
inline void print_progress(size_t done, size_t total, double elapsed_ms)
{
    constexpr int BAR = 30;
    int fill = int(BAR * done / total);
    std::cout << "\r  [";
    for (int i = 0; i < BAR; ++i) std::cout << (i < fill ? '=' : ' ');
    std::cout << "] " << done << "/" << total
              << "  (" << std::fixed << std::setprecision(0)
              << elapsed_ms / 1000.0 << "s)      " << std::flush;
}
