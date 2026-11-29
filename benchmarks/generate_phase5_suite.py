"""Generate deterministic synthetic Phase 5 benchmark fixtures:
- 12 HPatches-style homography pairs (h_01 .. h_12) with 1-based H_gt (3x3 float64)
- 12 MegaDepth/ScanNet-style calibrated 3D stereo pairs (p_01 .. p_12) with K_a, K_b, R_gt, t_gt (1-based intrinsics)
- 1-to-8 gallery sequence (g_query, g_01 .. g_08) for 1-to-many caching benchmarks
Saved as test/fixtures/downloads/phase5_bench_suite.safetensors (gitignored).
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "test" / "fixtures" / "downloads" / "phase5_bench_suite.safetensors"

H, W = 480, 640


def make_base_texture(seed: int, h: int = H, w: int = W) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    img = np.zeros((h, w, 3), dtype=np.float32)
    # Multi-frequency smooth + structured checkerboard/Gabor-like pattern + crisp corners
    for _ in range(18):
        fx = float(rng.uniform(4.0, 28.0))
        fy = float(rng.uniform(4.0, 24.0))
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        amp = float(rng.uniform(0.04, 0.12))
        col = rng.uniform(0.5, 1.2, size=3).astype(np.float32)
        wave = np.sin(2.0 * math.pi * (fx * xs + fy * ys) + ph) * np.cos(
            2.0 * math.pi * (0.5 * fy * xs - 0.7 * fx * ys) + ph * 0.5
        )
        img += (amp * wave)[..., None] * col[None, None, :]

    img += 0.45

    # Paint crisp randomized polygonal / circular / checkerboard blocks for strong keypoint repeatability
    for _ in range(95):
        cx = int(rng.integers(24, w - 24))
        cy = int(rng.integers(24, h - 24))
        rx = int(rng.integers(8, 28))
        ry = int(rng.integers(8, 28))
        y0, y1 = max(0, cy - ry), min(h, cy + ry)
        x0, x1 = max(0, cx - rx), min(w, cx + rx)
        patch_col = rng.uniform(0.05, 0.95, size=3).astype(np.float32)
        if rng.random() < 0.5:
            # Tilted / crisp rectangle
            img[y0:y1, x0:x1, :] = 0.65 * patch_col + 0.35 * img[y0:y1, x0:x1, :]
            # Inner contrasting bar for corner corners
            iy0, iy1 = max(0, cy - ry // 2), min(h, cy + ry // 2)
            ix0, ix1 = max(0, cx - rx // 2), min(w, cx + rx // 2)
            img[iy0:iy1, ix0:ix1, :] = 1.0 - patch_col
        else:
            yy, xx = np.ogrid[y0:y1, x0:x1]
            mask = ((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2 <= 1.0
            sub = img[y0:y1, x0:x1, :]
            sub[mask] = patch_col

    # High-frequency fine grain so dense & sparse detectors both lock crisply
    img += rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def bilinear_sample(img: np.ndarray, xb: np.ndarray, yb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample HxWx3 image at 1-based float coordinates (xb, yb) returning HxWx3 + valid mask."""
    h, w, _ = img.shape
    x0 = xb - 1.0
    y0 = yb - 1.0
    valid = (x0 >= 0.0) & (x0 <= w - 1.0) & (y0 >= 0.0) & (y0 <= h - 1.0)
    xc = np.clip(x0, 0.0, w - 1.0)
    yc = np.clip(y0, 0.0, h - 1.0)
    ix = np.floor(xc).astype(np.int32)
    iy = np.floor(yc).astype(np.int32)
    ix1 = np.minimum(ix + 1, w - 1)
    iy1 = np.minimum(iy + 1, h - 1)
    fx = (xc - ix)[..., None].astype(np.float32)
    fy = (yc - iy)[..., None].astype(np.float32)

    v00 = img[iy, ix]
    v10 = img[iy, ix1]
    v01 = img[iy1, ix]
    v11 = img[iy1, ix1]
    out = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v10) + fy * ((1.0 - fx) * v01 + fx * v11)
    return out.astype(np.float32), valid


def warp_homography_1based(img_a: np.ndarray, h_1based: np.ndarray, gain: float, bias: float, noise_std: float, rng: np.random.Generator) -> np.ndarray:
    """Warp img_a -> img_b where p_b = H_1based * p_a in 1-based coordinates."""
    h, w, _ = img_a.shape
    yy, xx = np.meshgrid(np.arange(1, h + 1, dtype=np.float64), np.arange(1, w + 1, dtype=np.float64), indexing="ij")
    h_inv = np.linalg.inv(h_1based)
    denom = h_inv[2, 0] * xx + h_inv[2, 1] * yy + h_inv[2, 2]
    xa = (h_inv[0, 0] * xx + h_inv[0, 1] * yy + h_inv[0, 2]) / denom
    ya = (h_inv[1, 0] * xx + h_inv[1, 1] * yy + h_inv[1, 2]) / denom
    warped, valid = bilinear_sample(img_a, xa, ya)
    bg = np.full_like(warped, 0.12)
    out = np.where(valid[..., None], warped, bg)
    out = gain * out + bias + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def make_homography_matrix(dx: float, dy: float, angle_deg: float, scale: float, px: float, py: float, shear: float = 0.0) -> np.ndarray:
    cx, cy = (W + 1) * 0.5, (H + 1) * 0.5
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    t_neg = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]])
    t_pos = np.array([[1.0, 0.0, cx + dx], [0.0, 1.0, cy + dy], [0.0, 0.0, 1.0]])
    aff = np.array([[scale * c, -scale * s + shear, 0.0], [scale * s, scale * c, 0.0], [px, py, 1.0]])
    hm = t_pos @ aff @ t_neg
    hm /= hm[2, 2]
    return hm.astype(np.float64)


def rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return (Rz @ Ry @ Rx).astype(np.float64)


def render_stereo_pair(rng: np.random.Generator, R_gt: np.ndarray, t_gt: np.ndarray, tex_seed: int, noise_std: float, gain: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render two 480x640 views of two textured 3D planes (depth 3.0m & 5.2m) with exact 1-based intrinsics."""
    fx, fy = 520.0, 515.0
    cx, cy = (W + 1) * 0.5, (H + 1) * 0.5
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    K_inv = np.linalg.inv(K)

    tex_back = make_base_texture(tex_seed, H, W)
    tex_front = make_base_texture(tex_seed + 1000, H, W)

    # Plane normals and distances in camera A frame: n' X + d = 0
    planes = [
        (np.array([0.04, -0.02, 1.0]), -5.0, tex_back),
        (np.array([-0.15, 0.08, 1.0]), -3.2, tex_front),
    ]

    # View A: front plane covers center circle/box, back plane fills rest
    yy, xx = np.meshgrid(np.arange(1, H + 1, dtype=np.float64), np.arange(1, W + 1, dtype=np.float64), indexing="ij")
    front_mask_a = (np.abs(xx - cx) < 165.0) & (np.abs(yy - cy) < 120.0)
    img_a = np.where(front_mask_a[..., None], tex_front, tex_back).astype(np.float32)

    # Render View B by raycasting View B pixels back onto the 3D planes in View A (front occludes back)
    rays_b = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ K_inv.T  # (H, W, 3)
    rays_a_dir = rays_b @ R_gt  # R_gt^T * ray_b = R_gt' * ray_b since X_b = R X_a + t => X_a = R' (lambda ray_b - t)
    R_t = R_gt.T
    cam_b_in_a = -(R_t @ t_gt)  # 3-vector origin of cam B in cam A frame

    best_depth = np.full((H, W), 1e9, dtype=np.float64)
    img_b = np.full((H, W, 3), 0.1, dtype=np.float32)

    for idx_plane, (n_vec, d_val, tex) in enumerate(planes):
        denom = rays_a_dir @ n_vec
        numer = -(n_vec @ cam_b_in_a + d_val)
        with np.errstate(divide="ignore", invalid="ignore"):
            lam = np.where(np.abs(denom) > 1e-6, numer / denom, -1.0)
        X_a = cam_b_in_a[None, None, :] + lam[..., None] * rays_a_dir
        za = X_a[..., 2]
        valid = (lam > 0.2) & (za > 0.2)
        p_a = X_a @ K.T
        xa = p_a[..., 0] / np.where(np.abs(p_a[..., 2]) > 1e-6, p_a[..., 2], 1.0)
        ya = p_a[..., 1] / np.where(np.abs(p_a[..., 2]) > 1e-6, p_a[..., 2], 1.0)
        if idx_plane == 1:
            valid &= (np.abs(xa - cx) < 165.0) & (np.abs(ya - cy) < 120.0)
        sampled, in_bounds = bilinear_sample(tex, xa, ya)
        take = valid & in_bounds & (lam < best_depth)
        best_depth = np.where(take, lam, best_depth)
        img_b = np.where(take[..., None], sampled, img_b)

    img_a = np.clip(img_a + rng.normal(0.0, noise_std, size=img_a.shape).astype(np.float32), 0.0, 1.0)
    img_b = np.clip(gain * img_b + rng.normal(0.0, noise_std, size=img_b.shape).astype(np.float32), 0.0, 1.0)
    return img_a.astype(np.float32), img_b.astype(np.float32), K, K


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    tensors: dict[str, np.ndarray] = {}

    # 1. 12 HPatches-style homography pairs (H_01..H_12)
    h_configs = [
        (14.0, -9.0, 3.5, 1.02, 0.00005, -0.00003, 0.0, 1.00, 0.00, 0.01),
        (-22.0, 16.0, -7.0, 0.94, -0.00012, 0.00008, 0.01, 0.95, 0.02, 0.012),
        (28.0, 12.0, 12.0, 1.08, 0.00018, 0.00010, -0.015, 0.90, 0.05, 0.015),
        (-18.0, -24.0, -16.0, 0.88, -0.00022, -0.00015, 0.02, 1.08, -0.03, 0.015),
        (35.0, -18.0, 22.0, 0.90, 0.00028, -0.00018, 0.01, 0.82, 0.08, 0.018),
        (-30.0, 25.0, -26.0, 1.15, -0.00025, 0.00022, -0.02, 0.78, 0.10, 0.02),
        (10.0, 18.0, 32.0, 0.85, 0.00032, 0.00015, 0.025, 1.12, -0.04, 0.02),
        (-26.0, -14.0, -35.0, 1.18, -0.00030, -0.00024, -0.02, 0.72, 0.12, 0.022),
        (20.0, -28.0, 40.0, 0.82, 0.00035, -0.00028, 0.015, 0.65, 0.15, 0.025),
        (-12.0, 22.0, -42.0, 1.22, -0.00036, 0.00030, -0.015, 0.60, 0.18, 0.025),
        (24.0, 20.0, 48.0, 0.78, 0.00040, 0.00028, 0.02, 0.58, 0.18, 0.028),
        (-20.0, -20.0, -52.0, 1.25, -0.00042, -0.00032, -0.02, 1.20, -0.05, 0.028),
    ]
    for idx, (dx, dy, ang, sc, px, py, sh, gain, bias, nstd) in enumerate(h_configs, 1):
        img_a = make_base_texture(100 + idx)
        H_gt = make_homography_matrix(dx, dy, ang, sc, px, py, sh)
        img_b = warp_homography_1based(img_a, H_gt, gain, bias, nstd, rng)
        tensors[f"h_{idx:02d}_img_a"] = img_a
        tensors[f"h_{idx:02d}_img_b"] = img_b
        tensors[f"h_{idx:02d}_H"] = H_gt

    # 2. 12 MegaDepth/ScanNet-style calibrated stereo pairs (P_01..P_12)
    p_configs = [
        (0.5, 4.0, -1.5, np.array([0.28, -0.04, 0.05]), 0.01, 1.0),
        (-1.0, -6.5, 2.0, np.array([-0.35, 0.08, 0.04]), 0.012, 0.96),
        (2.0, 9.0, -3.5, np.array([0.42, -0.10, 0.12]), 0.012, 0.92),
        (-2.5, -12.0, 5.0, np.array([-0.48, 0.12, -0.08]), 0.015, 1.05),
        (3.5, 15.0, -8.0, np.array([0.55, 0.15, 0.18]), 0.015, 0.88),
        (-4.0, -18.0, 11.0, np.array([-0.60, -0.18, 0.14]), 0.018, 0.84),
        (4.5, 21.0, -14.0, np.array([0.68, 0.12, -0.22]), 0.018, 0.80),
        (-5.0, -24.0, 17.0, np.array([-0.72, 0.22, 0.20]), 0.02, 0.78),
        (6.0, 27.0, -20.0, np.array([0.78, -0.24, 0.25]), 0.022, 0.74),
        (-6.5, -29.0, 24.0, np.array([-0.85, 0.26, -0.24]), 0.022, 0.72),
        (7.0, 32.0, -28.0, np.array([0.90, 0.28, 0.30]), 0.025, 0.68),
        (-7.5, -34.0, 30.0, np.array([-0.95, -0.25, 0.32]), 0.025, 1.12),
    ]
    for idx, (rx, ry, rz, t_raw, nstd, gain) in enumerate(p_configs, 1):
        R_gt = rot_xyz(rx, ry, rz)
        t_gt = (t_raw / np.linalg.norm(t_raw)).astype(np.float64)
        img_a, img_b, K_a, K_b = render_stereo_pair(rng, R_gt, t_gt, 500 + idx, nstd, gain)
        tensors[f"p_{idx:02d}_img_a"] = img_a
        tensors[f"p_{idx:02d}_img_b"] = img_b
        tensors[f"p_{idx:02d}_K_a"] = K_a
        tensors[f"p_{idx:02d}_K_b"] = K_b
        tensors[f"p_{idx:02d}_R"] = R_gt
        tensors[f"p_{idx:02d}_t"] = t_gt

    # 3. 1-to-8 gallery sequence for caching speedups
    g_query = make_base_texture(900)
    tensors["g_query"] = g_query
    for k in range(1, 9):
        Hk = make_homography_matrix(
            dx=6.0 * ((k % 4) - 1.5),
            dy=5.0 * ((k // 4) - 0.5),
            angle_deg=2.5 * (k - 4.5),
            scale=0.95 + 0.015 * k,
            px=0.00004 * (k - 4),
            py=-0.00003 * (k - 3),
        )
        tensors[f"g_{k:02d}"] = warp_homography_1based(g_query, Hk, 0.96, 0.01, 0.012, rng)

    save_file(tensors, str(OUT_PATH))
    print(f"Saved Phase 5 benchmark suite ({len(tensors)} tensors) -> {OUT_PATH}")


if __name__ == "__main__":
    main()
