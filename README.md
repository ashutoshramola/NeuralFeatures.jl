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
| 5 | Locally optimized RANSAC, calibrated relative pose and AUC metrics, multi-scale and flip inference, and per-image feature caches |

The implemented neural models run on CPU and NVIDIA CUDA. CPU uses FP32. CUDA also supports FP16 or mixed precision where the model's prepared backend supports it.

## Model checkpoints

All commercial / permissively licensed checkpoints are hosted lazily via [`Artifacts.toml`](Artifacts.toml) (`checkpoints-v0.1.0`), so `prepare(NF.XFeat())` automatically downloads and SHA-256 verifies weights on first use (no manual path required). You can also pass an explicit `checkpoint_path`, which is required for non-commercial (`:superpoint`) or registration-gated (`:eloftr_outdoor`) weights. Use `NeuralFeatures.checkpoint_info(id)` to inspect provenance and terms.

| Model | Checkpoint ID | Lazy Artifact | Output or role | Registry license |
| --- | --- | --- | --- | --- |
| XFeat / XFeat\* | `:xfeat` | Yes | Sparse features / semi-dense matches | Apache-2.0 |
| ALIKED-N16 | `:aliked_n16` | Yes | 128-D sparse descriptors | BSD-3-Clause |
| SuperPoint | `:superpoint` | Manual | 256-D sparse descriptors | Magic Leap non-commercial terms |
| LightGlue | `:lightglue_aliked`, `:lightglue_superpoint` | Yes | Sparse feature matching | Apache-2.0; pairing with SuperPoint requires its separate checkpoint |
| LoFTR Outdoor | `:loftr_outdoor` | Yes | Semi-dense coordinate matches | Apache-2.0 |
| EfficientLoFTR Outdoor | `:eloftr_outdoor` | Manual | Registry entry; implementation pending | Registration terms |
| TinyRoMa Outdoor | `:tiny_roma` | Yes | Dense warp | MIT |
| RoMa Outdoor | `:roma_outdoor` | Yes | Dense warp with DINOv2 and VGG19-BN | MIT; includes Apache-2.0 DINOv2 weights |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the documentation under [`docs/`](docs/architecture.md) ([architecture](docs/architecture.md), [coordinates](docs/coordinates.md), [checkpoints](docs/checkpoints.md), [benchmarks](docs/benchmarks.md)).

## Quick start

Commercial checkpoints download automatically on first call via `LazyArtifacts`; pass `checkpoint_path` only when overriding locally or using restricted weights. Examples below load real photographs via `FileIO` + `ImageCore`; without `ImageCore`, pass a plain grayscale `Matrix{Float32}` `(H, W)` in `[0, 1]` or wrap RGB arrays with `NF.ImageTensor(rgb, :HWC)`.

### CPU

```julia
using FileIO, ImageCore
import NeuralFeatures as NF

img_a = load("view1.jpg")
img_b = load("view2.jpg")

xfeat = NF.prepare(NF.XFeat())
features = NF.extract(xfeat, img_a)

star = NF.prepare(NF.XFeatStar())
matches = NF.match_images(star, img_a, img_b)
```

Keypoints use `(x, y)` in original-image pixels, with `(1, 1)` at the top-left pixel center.

### CUDA

Add `CUDA` and `cuDNN` to your application environment to load the CUDA extension.

```julia
using CUDA, cuDNN

CUDA.allowscalar(false)
ctx = NF.InferenceContext(NF.CUDABackend(; device=0); precision=NF.FP32())
star_gpu = NF.prepare(NF.XFeatStar(); context=ctx)
matches_gpu = NF.match_images(star_gpu, img_a, img_b)
matches_cpu = NF.to_host(matches_gpu)
```

### Grayscale and zero-dependency arrays

`ImageCore` grayscale (`Gray`) and RGB (`AbstractRGB`) matrices work directly, as do plain numeric arrays without `ImageCore`:

```julia
gray_a = Gray.(img_a)
features_gray = NF.extract(xfeat, gray_a)

# Zero-dependency numeric array form (H, W, 3) in [0, 1]:
rgb_f32 = Float32.(permutedims(channelview(float32.(img_a)), (2, 3, 1)))
features_tensor = NF.extract(xfeat, NF.ImageTensor(rgb_f32, :HWC))
```

### Adaptive matching

```julia
policy = NF.AdaptivePipeline(NF.XFeatStar(), NF.TinyRoMa();
    geometry=:homography, min_inliers=30, min_coverage=0.15f0, dense_samples=2000)
cascade = NF.prepare(policy)

ws = NF.workspace(cascade; height=size(img_a, 1), width=size(img_a, 2))
matches = NF.match_images!(ws, cascade, img_a, img_b)
```

The cascade accepts the fast stage when both verification thresholds are met. Otherwise it runs the fallback and samples coordinate matches from any dense warp. To override paths explicitly, pass `(fast=path_a, fallback=path_b)` (or nested `(fast=(extractor=path_a, matcher=path_b), fallback=tiny_path)` for `FeaturePipeline`). You can also call `NF.prepare(prepared_fast, prepared_fallback; geometry=:homography)` when both stages share an inference context.

### Geometric verification

```julia
verification = NF.verify_matches(matches;
    model=:homography, threshold=3.0,
    image_size_a=size(img_a), image_size_b=size(img_b))
inlier_matches = NF.filter_inliers(matches, verification)

@show verification.num_inliers verification.inlier_ratio verification.coverage
```

Use `:fundamental` for uncalibrated two-view geometry and `:homography` for a planar scene or pure camera rotation. Verification runs on the CPU. Filtering GPU matches keeps the result on the GPU. To sample a dense result directly, call `NF.sample_matches(warp; num_samples=2000, threshold=0.1f0)`.

### Relative pose and metrics

Use the intrinsics for the original pixel coordinates of each calibrated camera.
These steps take matches from a two-view pair with translation and scene depth.

```julia
K_a = [600.0 0.0 320.5; 0.0 600.0 240.5; 0.0 0.0 1.0]
K_b = copy(K_a)
essential = NF.estimate_essential(matches.keypoints_a, matches.keypoints_b, K_a, K_b;
    threshold=1.0, lo_iters=10)
pose = NF.recover_pose(essential, matches, K_a, K_b)
@show pose.num_inliers pose.R pose.t

# For a dataset, collect the larger of rotation and translation error per pair.
# Include failed pairs as Inf so they count against recall.
auc = NF.compute_auc([2.1, 6.3, 12.0, Inf], (5, 10, 20))
```

`NF.pose_angular_error` reports rotation and translation-direction errors in degrees.
`NF.homography_corner_error` reports mean corner reprojection error in pixels.
Set `lo_iters=0` on the geometric estimators or `verify_matches` to disable local optimization.

### Multi-scale matching

```julia
tta = NF.prepare(star; scales=(1.0, 0.75, 1.25), flip_horizontal=true,
    merge_radius=2.0, verify=true, geometry=:homography)
matches_tta = NF.match_images(tta, img_a, img_b)
```

Matches from the resized and flipped pairs are mapped back into the original images and merged by score. This wrapper also accepts CUDA-prepared matchers and can serve as a stage in an adaptive pipeline.

### One query against a gallery

```julia
img_c = load("view3.jpg")
gallery = [img_b, img_c]
results = NF.match_many(star, img_a, gallery)

cache = NF.FeatureCache(star; max_entries=64)
results = NF.match_many(cache, :query, img_a, [:view_b, :view_c], gallery)
again = NF.match_cached(cache, :query, img_a, :view_b, img_b)
@show cache.hits cache.misses
```

Use stable keys to reuse an encoding across calls. A positive capacity evicts the oldest entry when full. For explicit ownership, call `NF.encode_image(model, image)` and pair snapshots with `NF.match_encoded(model, a, b)`. FeaturePipeline, XFeatStar, LoFTR, TinyRoMa, and RoMa retain per-image features on the prepared model's CPU or CUDA device.

For a fixed-resolution stream, LoFTR, TinyRoMa, RoMa, and LightGlue feature pipelines can also reuse the pair-matching workspace. Each returned result owns its arrays.

```julia
model = NF.prepare(NF.TinyRoMa())
a = NF.encode_image(model, img_a)
b = NF.encode_image(model, img_b)
ws = NF.workspace(model; height=a.image_size[1], width=a.image_size[2],
                  height_b=b.image_size[1], width_b=b.image_size[2])
warp_ab = NF.match_encoded!(ws, model, a, b)
c = NF.encode_image(model, img_c)
warp_bc = NF.match_encoded!(ws, model, b, c)
```

For a LightGlue pipeline, use `NF.workspace(pipeline; height, width, max_keypoints_a, max_keypoints_b)` with capacities large enough for the stream.
