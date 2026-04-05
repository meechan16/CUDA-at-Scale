# How to Run the CUDA Image Processing Pipeline

## Prerequisites

Before running anything, make sure the following are installed on your machine (or the lab environment):

- **CUDA Toolkit 11.8 or newer** — includes `nvcc`, NPP libraries, and `cudart`
- **CMake 3.18 or newer**
- **GCC 9+ or Clang 12+** with C++17 support
- **Python 3.8+** (standard library only — no pip installs needed for dataset generation)

To verify your CUDA installation:
```bash
nvcc --version
nvidia-smi
```

---

## Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/cuda-image-processing.git
cd cuda-image-processing
```

---

## Step 2 — Generate the dataset

This creates 500 synthetic grayscale PNG images (256×256 px) in `data/input/`. No external libraries needed.

```bash
python3 scripts/generate_dataset.py --count 500 --size 256
```

You should see:
```
Generating 500 synthetic 256×256 grayscale PNGs …
  50/500
  100/500
  ...
  500/500
Done. 500 images written to data/input/
```

> **Optional:** If you want to use real images from the [USC SIPI database](https://sipi.usc.edu/database/database.php), download them into `data/input/` instead. The pipeline accepts `.png`, `.jpg`, and `.pgm` files.

---

## Step 3 — Build the CUDA project

```bash
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="75;80;86"
make -j$(nproc)
cd ..
```

**Choose the right CUDA architecture** for your GPU (`-DCMAKE_CUDA_ARCHITECTURES`):

| GPU | Architecture flag |
|---|---|
| Tesla T4, RTX 2080 | `75` |
| A100, RTX 3080 | `80` |
| RTX 3090, RTX 3080 Ti | `86` |
| A10, A30 | `86` |
| H100 | `90` |

If you're unsure, run `nvidia-smi` and look up your GPU model, or just pass all three: `"75;80;86"` (CMake will compile for each).

A successful build ends with:
```
[100%] Linking CXX executable cuda_image_proc
[100%] Built target cuda_image_proc
```

---

## Step 4 — Run the pipeline

```bash
mkdir -p data/output results
./build/cuda_image_proc data/input data/output
```

The program will print progress and a summary when done:

```
GPU: NVIDIA Tesla T4  (SM 7.5, 40 SMs, 15360 MB)

Found 500 images in data/input

  Processed 1/500: synth_0000.png
  Processed 50/500: synth_0049.png
  ...
  Processed 500/500: synth_0499.png

══ Summary ══════════════════════════════════
  Images processed  : 500
  Wall-clock time   : 1157.3 ms
  Avg per image     : 2.315 ms
  Log file          : results/processing_log.csv
═════════════════════════════════════════════
```

Processed images are written to `data/output/`. Per-image GPU timings are saved to `results/processing_log.csv`.

---

## Step 5 — Visualise results

```bash
python3 scripts/visualize_results.py
```

This reads `results/processing_log.csv` and produces:

- `results/comparison_grid.png` — side-by-side before/after thumbnails
- `results/report.html` — HTML summary with timing statistics
- An ASCII histogram of GPU times printed to the terminal

---

## One-shot script

If you just want to run everything at once:

```bash
bash run.sh --count 500
```

This runs all five steps above in order (generate → cmake → make → run → visualise).

To do a clean rebuild first:
```bash
bash run.sh --count 500 --clean
```

---

## Adjusting parameters

The binary accepts two optional positional arguments:

```bash
./build/cuda_image_proc [input_dir] [output_dir]
```

For example, to process images from a different folder:
```bash
./build/cuda_image_proc /path/to/my/images data/output
```

To change the number of concurrent CUDA streams (default: 4), edit the `Config` struct at the top of `src/main.cu` and rebuild:
```cpp
struct Config {
    int num_streams = 4;  // change this
    ...
};
```

---

## Troubleshooting

**`nvcc not found`**
Add the CUDA toolkit to your PATH:
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

**`NPP library not found` during cmake**
Make sure you installed the full CUDA toolkit (not just the driver). On Ubuntu:
```bash
sudo apt install cuda-toolkit-12-x   # replace 12-x with your version
```

**`CUDA error: no kernel image is available for execution`**
Your GPU architecture isn't in the compiled list. Check your GPU with `nvidia-smi`, find its `sm_XX` code, and rebuild:
```bash
cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES="XX"
make -j$(nproc)
```

**`stb_image.h: No such file or directory`**
Download the single-header STB library into `include/`:
```bash
curl -o include/stb_image.h \
  https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
curl -o include/stb_image_write.h \
  https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
```

**Out of GPU memory**
Reduce the number of concurrent streams or process fewer images at once by splitting `data/input/` into smaller batches.
