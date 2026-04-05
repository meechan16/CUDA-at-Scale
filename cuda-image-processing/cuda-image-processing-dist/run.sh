#!/usr/bin/env bash
# run.sh — Build and execute the CUDA image processing pipeline
# Usage:  bash run.sh [--count 500] [--clean]

set -euo pipefail

COUNT=500
CLEAN=0
for arg in "$@"; do
    case $arg in
        --count=*) COUNT="${arg#*=}" ;;
        --clean)   CLEAN=1 ;;
    esac
done

echo "═══════════════════════════════════════════════════"
echo "  CUDA NPP Batch Image Processing Pipeline"
echo "═══════════════════════════════════════════════════"

# ── Step 1: Generate synthetic dataset ──────────────────────────────────────
echo ""
echo "→ [1/4] Generating synthetic dataset ($COUNT images)…"
python3 scripts/generate_dataset.py --count "$COUNT" --size 256

# ── Step 2: Build ────────────────────────────────────────────────────────────
echo ""
echo "→ [2/4] Building CUDA project…"
if [[ $CLEAN -eq 1 ]] && [[ -d build ]]; then
    rm -rf build
fi

mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;80;86" \
         -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > cmake_log.txt 2>&1
make -j"$(nproc)" 2>&1 | tee build_log.txt
cd ..

# ── Step 3: Run CUDA pipeline ────────────────────────────────────────────────
echo ""
echo "→ [3/4] Running GPU pipeline…"
mkdir -p data/output results
./build/cuda_image_proc data/input data/output 2>&1 | tee results/stdout.log

# ── Step 4: Visualise ────────────────────────────────────────────────────────
echo ""
echo "→ [4/4] Generating results visualisation…"
python3 scripts/visualize_results.py

echo ""
echo "═══════════════════════════════════════════════════"
echo "  Done.  Check results/ for report & images."
echo "═══════════════════════════════════════════════════"
