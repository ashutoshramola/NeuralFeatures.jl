"""Pack real-world image datasets (HPatches or MegaDepth/ScanNet pose CSV manifests)
into deterministic SafeTensors bundles consumable by `benchmarks/real_datasets.jl --bundle`.

Stored tensor layout matches `benchmarks/phase5.jl`:
- Images: `(H, W, 3)` float32 in `[0, 1]` (`h_XX_img_a/b`, `p_XX_img_a/b`)
- Homographies: `(3, 3)` float64 1-based (`h_XX_H`)
- Intrinsics & poses: `(3, 3)` float64 (`p_XX_K_a`, `p_XX_K_b`, `p_XX_R`) and `(3,)` float64 (`p_XX_t`)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "oracle"))
from _safetensors_io import save_deterministic_safetensors  # noqa: E402


def load_rgb_f32(path: Path, resize_hw: tuple[int, int] | None = None) -> np.ndarray:
    img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if resize_hw is not None:
        th, tw = resize_hw
        img_rgb = cv2.resize(img_rgb, (tw, th), interpolation=cv2.INTER_AREA)
    return (img_rgb.astype(np.float32) / 255.0).clip(0.0, 1.0)


def parse_hpatches_h_0based(path: Path) -> np.ndarray:
    vals = [float(tok) for tok in path.read_text(encoding="utf-8").split()]
    if len(vals) != 9:
        raise ValueError(f"Expected 9 homography values in {path}, got {len(vals)}")
    return np.asarray(vals, dtype=np.float64).reshape(3, 3)


def pixel_transform(sx: float, sy: float, zero_based: bool) -> np.ndarray:
    """Map input pixel centers to one-based centers after a full-frame resize."""
    offset = 0.5 if zero_based else -0.5
    return np.array([[sx, 0.0, 0.5 + sx * offset],
                     [0.0, sy, 0.5 + sy * offset],
                     [0.0, 0.0, 1.0]], dtype=np.float64)


def h_to_1based(h0: np.ndarray, sx_a: float = 1.0, sy_a: float = 1.0, sx_b: float = 1.0, sy_b: float = 1.0) -> np.ndarray:
    a = pixel_transform(sx_a, sy_a, True)
    b = pixel_transform(sx_b, sy_b, True)
    return b @ h0 @ np.linalg.inv(a)


def _validate_max_pairs(max_pairs: int | None) -> None:
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError("--max-pairs must be positive")


def pack_hpatches(hpatches_dir: Path, max_pairs: int | None, resize_hw: tuple[int, int] | None) -> dict[str, torch.Tensor]:
    _validate_max_pairs(max_pairs)
    tensors: dict[str, torch.Tensor] = {}
    seqs = sorted(p for p in hpatches_dir.iterdir() if p.is_dir() and (p.name.startswith("v_") or p.name.startswith("i_")))
    idx = 0
    for seq in seqs:
        ref = next((seq / f"1.{ext}" for ext in ("ppm", "png", "jpg", "jpeg", "pgm") if (seq / f"1.{ext}").is_file()), None)
        if ref is None:
            continue
        raw_a = load_rgb_f32(ref, None)
        ha0, wa0 = raw_a.shape[:2]
        img_a = load_rgb_f32(ref, resize_hw) if resize_hw else raw_a
        ha1, wa1 = img_a.shape[:2]

        for k in range(2, 7):
            tgt = next((seq / f"{k}.{ext}" for ext in ("ppm", "png", "jpg", "jpeg", "pgm") if (seq / f"{k}.{ext}").is_file()), None)
            h_file = seq / f"H_1_{k}"
            if tgt is None or not h_file.is_file():
                continue
            raw_b = load_rgb_f32(tgt, None)
            hb0, wb0 = raw_b.shape[:2]
            img_b = load_rgb_f32(tgt, resize_hw) if resize_hw else raw_b
            hb1, wb1 = img_b.shape[:2]

            h0 = parse_hpatches_h_0based(h_file)
            h1 = h_to_1based(h0, wa1 / wa0, ha1 / ha0, wb1 / wb0, hb1 / hb0)
            idx += 1
            pfx = f"h_{idx:02d}"
            # SafeTensors requires distinct storage for the repeated reference in each pair.
            tensors[f"{pfx}_img_a"] = torch.from_numpy(img_a.copy(order="C"))
            tensors[f"{pfx}_img_b"] = torch.from_numpy(np.ascontiguousarray(img_b))
            tensors[f"{pfx}_H"] = torch.from_numpy(np.ascontiguousarray(h1))
            if max_pairs is not None and idx >= max_pairs:
                return tensors
    if idx == 0:
        raise RuntimeError(f"No valid HPatches pairs found in {hpatches_dir}")
    return tensors


def pack_pose_csv(csv_path: Path, zero_based_intrinsics: bool, max_pairs: int | None, resize_hw: tuple[int, int] | None) -> dict[str, torch.Tensor]:
    _validate_max_pairs(max_pairs)
    tensors: dict[str, torch.Tensor] = {}
    base_dir = csv_path.resolve().parent
    idx = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            pa = Path(row["img_a"]) if Path(row["img_a"]).is_absolute() else base_dir / row["img_a"]
            pb = Path(row["img_b"]) if Path(row["img_b"]).is_absolute() else base_dir / row["img_b"]
            raw_a = load_rgb_f32(pa, None)
            raw_b = load_rgb_f32(pb, None)
            img_a = load_rgb_f32(pa, resize_hw) if resize_hw else raw_a
            img_b = load_rgb_f32(pb, resize_hw) if resize_hw else raw_b
            sx_a, sy_a = img_a.shape[1] / raw_a.shape[1], img_a.shape[0] / raw_a.shape[0]
            sx_b, sy_b = img_b.shape[1] / raw_b.shape[1], img_b.shape[0] / raw_b.shape[0]

            ka = pixel_transform(sx_a, sy_a, zero_based_intrinsics) @ np.array(
                [
                    [float(row["fx_a"]), 0.0, float(row["cx_a"])],
                    [0.0, float(row["fy_a"]), float(row["cy_a"])],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            kb = pixel_transform(sx_b, sy_b, zero_based_intrinsics) @ np.array(
                [
                    [float(row["fx_b"]), 0.0, float(row["cx_b"])],
                    [0.0, float(row["fy_b"]), float(row["cy_b"])],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            r = np.array(
                [
                    [float(row["r11"]), float(row["r12"]), float(row["r13"])],
                    [float(row["r21"]), float(row["r22"]), float(row["r23"])],
                    [float(row["r31"]), float(row["r32"]), float(row["r33"])],
                ],
                dtype=np.float64,
            )
            t = np.array([float(row["tx"]), float(row["ty"]), float(row["tz"])], dtype=np.float64)
            idx += 1
            pfx = f"p_{idx:02d}"
            tensors[f"{pfx}_img_a"] = torch.from_numpy(np.ascontiguousarray(img_a))
            tensors[f"{pfx}_img_b"] = torch.from_numpy(np.ascontiguousarray(img_b))
            tensors[f"{pfx}_K_a"] = torch.from_numpy(np.ascontiguousarray(ka))
            tensors[f"{pfx}_K_b"] = torch.from_numpy(np.ascontiguousarray(kb))
            tensors[f"{pfx}_R"] = torch.from_numpy(np.ascontiguousarray(r))
            tensors[f"{pfx}_t"] = torch.from_numpy(np.ascontiguousarray(t))
            if max_pairs is not None and idx >= max_pairs:
                break
    if idx == 0:
        raise RuntimeError(f"No valid rows found in {csv_path}")
    return tensors


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack real datasets into SafeTensors bundles for NeuralFeatures benchmarks.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hpatches-dir", type=Path, help="Path to HPatches hpatches-sequences-release directory")
    src.add_argument("--pose-csv", type=Path, help="Path to calibrated pose CSV manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output .safetensors path")
    parser.add_argument("--max-pairs", type=int, default=None, help="Maximum number of pairs to pack")
    parser.add_argument("--resize", type=int, nargs=2, metavar=("H", "W"), default=None, help="Optional resize height width")
    parser.add_argument("--zero-based-intrinsics", action="store_true", help="Convert 0-based cx/cy to 1-based Julia pixel centers")
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs <= 0:
        parser.error("--max-pairs must be positive")
    if args.resize is not None and (args.resize[0] <= 0 or args.resize[1] <= 0):
        parser.error("--resize dimensions must be positive")

    resize_hw = tuple(args.resize) if args.resize is not None else None
    if args.hpatches_dir is not None:
        tensors = pack_hpatches(args.hpatches_dir, args.max_pairs, resize_hw)
        meta = {"source": "hpatches", "coord_origin": "1-based"}
    else:
        tensors = pack_pose_csv(args.pose_csv, args.zero_based_intrinsics, args.max_pairs, resize_hw)
        meta = {"source": "pose_csv", "coord_origin": "1-based"}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    digest = save_deterministic_safetensors(tensors, args.output, metadata=meta)
    print(f"Packed {len(tensors)} tensors -> {args.output} (sha256={digest})")


if __name__ == "__main__":
    main()
