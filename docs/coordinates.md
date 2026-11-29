# Coordinate Conventions & Image Layouts

`NeuralFeatures.jl` uses a single consistent coordinate convention across all extractors, sparse/semi-dense matchers, `DenseWarp` outputs, and geometric verification routines.

## Pixel Coordinates

- All public keypoint coordinates `(x, y)` are in **original-image 1-based pixel-center coordinates**:
  - `(1, 1)` is the center of the top-left pixel (`img[1, 1]`).
  - `(W, H)` is the center of the bottom-right pixel (`img[H, W]`).
- The inclusive image pixel footprint spans:
  $$x \in [0.5,\; W + 0.5], \qquad y \in [0.5,\; H + 0.5]$$
- Keypoint matrices in `Features` and `CoordinateMatches` have shape `(2, N)` where row `1` is `x` (horizontal column direction) and row `2` is `y` (vertical row direction).
- Image sizes passed to `Features.image_size`, `DenseWarp.size_a`/`size_b`, `workspace(...; height, width)`, `spatial_coverage`, and `homography_corner_error` always use `(height, width)` order.

## Explicit `ImageTensor` Layouts

Plain `AbstractMatrix{<:Real}` arguments are interpreted as `(height, width)` grayscale images (`:HW`). Multi-channel or pre-transposed tensors must be wrapped in `ImageTensor(data, layout)` with one of:

| Layout tag | Array dimensions | Channel / layout semantics |
| --- | --- | --- |
| `:HW` | `(H, W)` | Single-channel grayscale |
| `:HWC` | `(H, W, C)` | Julia column-major image (`C in (1, 3)`) |
| `:CHW` | `(C, H, W)` | Channel-first row/column order |
| `:WHC` | `(W, H, C)` | Width-first packed image |
| `:NCHW` | `(N, C, H, W)` | PyTorch-style batch-first layout (`N == 1`) |
| `:WHCB` | `(W, H, C, B)` | Native internal/CUDA layout (`B == 1`, zero transpose on device) |

For GPU zero-H2D inference, upload `:WHCB` arrays directly via `CuArray` (avoiding host-to-device transfers per inference call).

## Dense Warp (`DenseWarp`) Grid Mapping

`TinyRoMa` and `RoMa` return `DenseWarp(warp, confidence, size_a, size_b)`:
- `warp` has shape `(2, W_grid, H_grid)` and stores target `(x_b, y_b)` in image B's original 1-based pixel-center coordinates.
- Source grid cell `(i, j)` (`1 <= i <= W_grid`, `1 <= j <= H_grid`) corresponds to image A's 1-based coordinate:
  $$x_a(i) = 0.5 + (i - 0.5) \frac{W_a}{W_{\text{grid}}}, \qquad y_a(j) = 0.5 + (j - 0.5) \frac{H_a}{H_{\text{grid}}}$$
- `sample_matches(warp; num_samples=5000, threshold=0.0f0)` converts `DenseWarp` into `CoordinateMatches` deterministically on both CPU and CUDA using an up-to-16x16 spatial bucket pass followed by confidence ranking.

## Converting to/from 0-Based Frameworks (OpenCV / PyTorch)

When comparing coordinates, homographies, or camera intrinsics against 0-based pixel-center frameworks (such as OpenCV or PyTorch `kpts` where `(0, 0)` is the top-left pixel center):

- **Points:** $(x_0, y_0) = (x_1 - 1,\; y_1 - 1)$.
- **Intrinsics $K$:** Shift principal point $(c_{x,0}, c_{y,0}) = (c_{x,1} - 1,\; c_{y,1} - 1)$.
- **Homography $H$ ($p_b \sim H p_a$):**
  $$H_0 = T(-1)\, H_1\, T(+1), \qquad T(d) = \begin{pmatrix} 1 & 0 & d \\ 0 & 1 & d \\ 0 & 0 & 1 \end{pmatrix}$$
- **Fundamental Matrix $F$ ($p_b^\top F p_a = 0$):**
  $$F_0 = T(-1)^{-\top}\, F_1\, T(-1)^{-1} = T(+1)^\top F_1\, T(+1)$$
