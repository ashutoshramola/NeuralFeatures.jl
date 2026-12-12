# Benchmarks

`NeuralFeatures.jl` includes both synthetic throughput suites (`benchmarks/phase5.jl`) and real-dataset evaluation tooling (`benchmarks/real_datasets.jl` and `benchmarks/pack_real_dataset.py`).

## 1. Synthetic Suite (`phase5.jl`)

Generate the 24-pair `640×480` homography + calibrated pose suite and 1-to-8 gallery cache fixture, then run CPU and CUDA benchmarks:

```bash
.\tools\oracle\.venv\Scripts\python.exe benchmarks\generate_phase5_suite.py
julia --project=benchmarks benchmarks\phase5.jl
```

## 2. Real-World Dataset Benchmarks (`real_datasets.jl`)

### Smoke check (`XFeatStarWorkspace` vs allocating + `XFeat` + `ALIKED+LightGlue`)

```bash
julia --project=benchmarks benchmarks\real_datasets.jl --smoke
```

### Official HPatches (`P5`/`P6` PGM/PPM sequences)

Official `hpatches-sequences-release` sequences (`v_*` viewpoint and `i_*` illumination folders with `1.ppm`..`6.ppm` and `H_1_2`..`H_1_6`) are read natively in pure Julia. Zero-based HPatches homographies $H_0$ are automatically converted to `NeuralFeatures`'s 1-based `(1, 1)` pixel-center convention via $T H_0 T^{-1}$ where $T = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 0 & 0 & 1 \end{bmatrix}$:

```bash
julia --project=benchmarks benchmarks\real_datasets.jl --hpatches /path/to/hpatches-sequences-release --max-pairs 100
```

### Calibrated Two-View Pose CSV (MegaDepth / ScanNet)

Provide a CSV with columns `img_a,img_b,fx_a,fy_a,cx_a,cy_a,fx_b,fy_b,cx_b,cy_b,r11,r12,r13,r21,r22,r23,r31,r32,r33,tx,ty,tz`. Pass `--zero-based-intrinsics` when `cx`/`cy` use 0-based pixel centers:

```bash
julia --project=benchmarks benchmarks\real_datasets.jl --pose-csv /path/to/scannet_pairs.csv --zero-based-intrinsics --max-pairs 100
```

### Packed SafeTensors Bundles (PNG/JPEG datasets)

For PNG/JPEG images (or resized multi-resolution runs), pack the dataset deterministically first with Python + OpenCV and run `--bundle`:

```bash
python benchmarks/pack_real_dataset.py --hpatches-dir /path/to/hpatches --resize 480 640 --output suite.safetensors
julia --project=benchmarks benchmarks/real_datasets.jl --bundle suite.safetensors
```

Pass `--cpu-only` or `--cuda-only` to isolate a backend.
