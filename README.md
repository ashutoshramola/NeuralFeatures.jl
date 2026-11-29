# NeuralFeatures.jl

Pure Julia deep-learning feature extraction, image matching, and geometric verification for Julia 1.13 and later. The core package has **zero third-party runtime dependencies**. CPU inference uses Julia kernels and stdlib BLAS/LAPACK. Optional CUDA and ImageCore extensions activate when their packages are loaded.

## Implemented features

| Phase | Features |
| --- | --- |
| 0 | SHA-256 checkpoint verification, per-checkpoint license metadata, and a strict memory-mapped SafeTensors reader |
| 1 | XFeat sparse features and XFeat\* semi-dense matching with offset refinement |
| 2 | ALIKED-N16 and SuperPoint extraction, LightGlue with 2D rotary embeddings and adaptive depth and width, and composable `FeaturePipeline` |
| 3 | LoFTR Outdoor, TinyRoMa Outdoor, and Full RoMa Outdoor. Dense matchers return a `DenseWarp` with deterministic, spatially distributed sampling |
| 4 | Homography and fundamental-matrix verification, inlier filtering, spatial coverage, `AdaptivePipeline`, and direct ImageCore inference |

The implemented neural models run on CPU and NVIDIA CUDA. CPU uses FP32. CUDA also supports FP16 or mixed precision where the model's prepared backend supports it.

## Model checkpoints

Pass local SafeTensors paths to `prepare`. The registry validates the checkpoint digest and records its source and terms. Use `NeuralFeatures.checkpoint_info(id)` to inspect a checkpoint, or `NeuralFeatures.checkpoints()` to list the registry.

| Model | Checkpoint ID | Output or role | Registry license |
| --- | --- | --- | --- |
| XFeat / XFeat\* | `:xfeat` | Sparse features / semi-dense matches | Apache-2.0 |
| ALIKED-N16 | `:aliked_n16` | 128-D sparse descriptors | BSD-3-Clause |
| SuperPoint | `:superpoint` | 256-D sparse descriptors | Magic Leap non-commercial terms |
| LightGlue | `:lightglue_aliked`, `:lightglue_superpoint` | Sparse feature matching | Apache-2.0; pairing with SuperPoint requires its separate checkpoint |
| LoFTR Outdoor | `:loftr_outdoor` | Semi-dense coordinate matches | Apache-2.0 |
| EfficientLoFTR Outdoor | `:eloftr_outdoor` | Registry entry; implementation pending | Registration terms |
| TinyRoMa Outdoor | `:tiny_roma` | Dense warp | MIT |
| RoMa Outdoor | `:roma_outdoor` | Dense warp with DINOv2 and VGG19-BN | MIT; includes Apache-2.0 DINOv2 weights |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for checkpoint provenance and terms.

## Quick start

Run the examples from an environment with `NeuralFeatures` installed. Set the two checkpoint paths to your local converted files. The sample grayscale matrices use `(height, width)` and intensities in `[0, 1]`. For ordinary numeric RGB arrays, use `NF.ImageTensor(rgb, :HWC)`.

### CPU

```julia
import NeuralFeatures as NF

xfeat_path = "xfeat.safetensors"
tiny_path = "tiny_roma_v1_outdoor.safetensors"
img_a = rand(Float32, 480, 640)
img_b = circshift(img_a, (4, 12))

xfeat = NF.prepare(NF.XFeat(); checkpoint_path=xfeat_path)
features = NF.extract(xfeat, img_a)

star = NF.prepare(NF.XFeatStar(); checkpoint_path=xfeat_path)
matches = NF.match_images(star, img_a, img_b)
```

Keypoints use `(x, y)` in original-image pixels, with `(1, 1)` at the top-left pixel center.

### CUDA

Add `CUDA` and `cuDNN` to your application environment to load the CUDA extension.

```julia
using CUDA, cuDNN

CUDA.allowscalar(false)
ctx = NF.InferenceContext(NF.CUDABackend(; device=0); precision=NF.FP32())
star_gpu = NF.prepare(NF.XFeatStar(); context=ctx, checkpoint_path=xfeat_path)
matches_gpu = NF.match_images(star_gpu, img_a, img_b)
matches_cpu = NF.to_host(matches_gpu)
```

### ImageCore

Add `ImageCore` to your application environment to pass grayscale and RGB color matrices directly.

```julia
using ImageCore

gray = Gray{N0f8}.(img_a)
rgb = map(v -> RGB{N0f8}(v, v, v), img_b)
features = NF.extract(xfeat, gray)
matches = NF.match_images(star, gray, rgb)
```

### Adaptive matching

```julia
policy = NF.AdaptivePipeline(NF.XFeatStar(), NF.TinyRoMa();
    geometry=:homography, min_inliers=30, min_coverage=0.15f0, dense_samples=2000)
cascade = NF.prepare(policy; checkpoint_path=(fast=xfeat_path, fallback=tiny_path))

ws = NF.workspace(cascade; height=size(img_a, 1), width=size(img_a, 2))
matches = NF.match_images!(ws, cascade, img_a, img_b)
```

The cascade accepts the fast stage when both verification thresholds are met. Otherwise it runs the fallback and samples coordinate matches from any dense warp. A nested `FeaturePipeline` accepts a checkpoint tuple such as `(fast=(extractor=path_a, matcher=path_b), fallback=tiny_path)`. You can also call `NF.prepare(prepared_fast, prepared_fallback; geometry=:homography)` when both stages share an inference context.

### Geometric verification

```julia
verification = NF.verify_matches(matches;
    model=:homography, threshold=3.0,
    image_size_a=size(img_a), image_size_b=size(img_b))
inlier_matches = NF.filter_inliers(matches, verification)

@show verification.num_inliers verification.inlier_ratio verification.coverage
```

Use `:fundamental` for uncalibrated two-view geometry and `:homography` for a planar scene or pure camera rotation. Verification runs on the CPU. Filtering GPU matches keeps the result on the GPU. To sample a dense result directly, call `NF.sample_matches(warp; num_samples=2000, threshold=0.1f0)`.
