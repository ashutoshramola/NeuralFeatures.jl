# NeuralFeatures.jl Architecture

`NeuralFeatures.jl` is a pure-Julia (`Julia >= 1.13`) library for local visual feature extraction, sparse and dense image matching, geometric verification, relative pose estimation, and 1-to-many feature caching.

## Zero-Dependency Core

Core `[deps]` in `Project.toml` are strictly Julia standard libraries:

- `Artifacts` & `LazyArtifacts` — lazy content-addressed weight download via `Artifacts.toml`
- `LinearAlgebra` — BLAS/LAPACK matrix multiplication, SVD, and Cholesky factorization
- `Mmap` — read-only memory-mapped `SafeTensors` weight loading
- `SHA` — cryptographic SHA-256 verification of resolved checkpoints

No Python runtime, PyTorch, ONNX Runtime, or third-party Julia packages are required at runtime for CPU inference.

## Package Extensions (`[weakdeps]`)

- **`NeuralFeaturesCUDAExt`** (`CUDA`, `cuDNN`): native NVIDIA GPU inference (`CUDABackend()`), `FP32()`, `FP16()`, and `MixedPrecision(FP16(), FP32())` Tensor Core paths, device-resident outputs, GPU `DenseWarp` sampling, CUDA `filter_inliers`, and GPU `FeatureCache` / `MultiScaleMatcher`. Tested with `CUDA.allowscalar(false)`.
- **`NeuralFeaturesImageCoreExt`** (`ImageCore`): zero-friction adapters accepting `AbstractMatrix{<:Gray}` and `AbstractMatrix{<:AbstractRGB}` directly in `ImageTensor`, `extract`, `extract!`, `encode_image`, `match_images`, and `match_images!`.

## Module Layout

- `src/api/` — immutable model specifications (`AbstractModelSpec`, `FeaturePipeline`, `AdaptivePipeline`, `MultiScaleMatcher`), explicit tensor containers (`ImageTensor`), result types (`Features`, `SparseMatches`, `CoordinateMatches`, `DenseWarp`, `GeometricVerification`, `RelativePose`), and inference entrypoints (`prepare`, `extract(!)`, `match_features(!)`, `match_images(!)`, `sample_matches`, `to_host`).
- `src/checkpoints/` — typed checkpoint metadata registry (`CheckpointSpec`, `checkpoints`, `checkpoint_info`), local + `Artifacts.toml` resolver (`resolve_checkpoint`), and an internal zero-dep bounded-JSON `Mmap` SafeTensors parser with strict header, UTF-8, offset-gap, overlap, and alignment checks.
- `src/execution/` — concrete backend (`CPU`, `CUDABackend`) and precision (`FP32`, `FP16`, `MixedPrecision`) policies plus single-owner leased scratch workspaces (`CPUWorkspace`, model-specific workspaces).
- `src/cpu/` — pure-Julia operators (`conv2d!`, `depthwise_conv2d!`, `deform_conv2d!`, `instancenorm2d!`, `layernorm!`, `resize_bilinear!`, `resize_bicubic!`, `grid_sample_2d!`, `nms_5x5!`, `topk_desc!`, `mnn_tiled!`, `sdpa!`, `loftr_linear_attention!`, `roma_gp_posterior!`), MSAC/LO-RANSAC geometric verification (`src/cpu/geometry.jl`), and calibrated pose/AUC estimation (`src/cpu/pose.jl`).
- `src/models/` — per-model weight loaders, scratch workspaces, and forward passes (`xfeat/`, `superpoint/`, `lightglue/`, `aliked/`, `loftr/`, `tiny_roma/`, `roma/`), plus composable wrappers (`pipeline.jl`, `adaptive.jl`, `multiscale.jl`, `cache.jl`).

## Concurrency, Memory & Precision Design

- **Immutable `PreparedModel`:** Contains backend-packed, batch-norm-folded parameters so one prepared model can be shared safely across Julia tasks.
- **Single-Owner Workspaces (`workspace` + `!` APIs):** Caller-owned scratch workspaces use an atomic lease guard to eliminate concurrent aliasing and avoid repeated heap or VRAM allocations in hot loops.
- **8 GB VRAM Budget (Full `RoMa`):** Full `RoMa` (`DINOv2 ViT-L/14 + VGG19-BN + GP matcher + ConvRefiners`) shares pooled GPU scratch across VGG pyramids and coarse/fine refiners, keeping default `560 -> 864` inference well below 4 GiB FP32 and 3 GiB MixedPrecision pool usage on an 8 GB GPU.
- **Composability:**
  - `FeaturePipeline(extractor, matcher)` validates descriptor family (`XFeatDescriptor`, `ALIKEDDescriptor`, `SuperPointDescriptor`) and dimension (`64`/`128`/`256`) at construction time.
  - `AdaptivePipeline(fast, fallback; ...)` runs `fast`, evaluates `verify_matches` inliers and spatial coverage, and escalates difficult pairs to `fallback` only when thresholds fail.
  - `MultiScaleMatcher` adds multi-scale and optional horizontal-flip TTA passes with spatial-grid duplicate suppression and optional geometric filtering.
  - `FeatureCache` + `encode_image` / `match_encoded` / `match_many` store per-image sparse features or full backbone feature maps (across `FeaturePipeline`, `XFeatStar`, `LoFTR`, `TinyRoMa`, and `RoMa`) for 1-to-many workloads.
