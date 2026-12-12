import math
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from _safetensors_io import load_verified_torch_checkpoint, save_deterministic_safetensors, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "loftr_ref"
LOFTR_COMMIT = "df7ca80f917334b94cfbe32cc2901e09a80e70a8"
LOFTR_CKPT_SHA256 = "21f5bec5968178e8bc8b7633441836fe5de4f47d861dd2cd7dc38e271b0479ec"


def install_shims() -> None:
    # Minimal shims for yacs and kornia subpix/grid matching upstream LoFTR usage
    if "yacs" not in sys.modules:
        yacs_mod = types.ModuleType("yacs")
        yacs_cfg = types.ModuleType("yacs.config")

        class CfgNode(dict):
            def __getattr__(self, name):
                try:
                    return self[name]
                except KeyError as exc:
                    raise AttributeError(name) from exc

            def __setattr__(self, name, value):
                self[name] = value

        yacs_cfg.CfgNode = CfgNode
        yacs_mod.config = yacs_cfg
        sys.modules["yacs"] = yacs_mod
        sys.modules["yacs.config"] = yacs_cfg

    if "kornia" not in sys.modules:
        kornia_mod = types.ModuleType("kornia")
        geom_mod = types.ModuleType("kornia.geometry")
        subpix_mod = types.ModuleType("kornia.geometry.subpix")
        dsnt_mod = types.ModuleType("kornia.geometry.subpix.dsnt")
        utils_mod = types.ModuleType("kornia.utils")
        grid_mod = types.ModuleType("kornia.utils.grid")

        def create_meshgrid(height: int, width: int, normalized_coordinates: bool = True, device=None, dtype=torch.float32):
            xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype) if normalized_coordinates else torch.arange(0, width, device=device, dtype=dtype)
            ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype) if normalized_coordinates else torch.arange(0, height, device=device, dtype=dtype)
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            return torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # [1, H, W, 2]

        def spatial_expectation2d(input: torch.Tensor, normalized_coordinates: bool = True) -> torch.Tensor:
            batch_size, channels, height, width = input.shape
            grid = create_meshgrid(height, width, normalized_coordinates, input.device, input.dtype)
            pos_x = grid[..., 0].reshape(1, 1, -1)
            pos_y = grid[..., 1].reshape(1, 1, -1)
            probs = input.reshape(batch_size, channels, -1)
            expected_x = torch.sum(pos_x * probs, dim=-1, keepdim=True)
            expected_y = torch.sum(pos_y * probs, dim=-1, keepdim=True)
            return torch.cat([expected_x, expected_y], dim=-1)  # [B, C, 2]

        dsnt_mod.spatial_expectation2d = spatial_expectation2d
        subpix_mod.dsnt = dsnt_mod
        geom_mod.subpix = subpix_mod
        grid_mod.create_meshgrid = create_meshgrid
        utils_mod.grid = grid_mod
        kornia_mod.geometry = geom_mod
        kornia_mod.utils = utils_mod

        sys.modules["kornia"] = kornia_mod
        sys.modules["kornia.geometry"] = geom_mod
        sys.modules["kornia.geometry.subpix"] = subpix_mod
        sys.modules["kornia.geometry.subpix.dsnt"] = dsnt_mod
        sys.modules["kornia.utils"] = utils_mod
        sys.modules["kornia.utils.grid"] = grid_mod


def export_clean_safetensors(name: str, state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    clean = {}
    for k, v in sorted(state_dict.items()):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            if t.is_floating_point():
                t = t.float()
            clean[k] = t
    digest = save_deterministic_safetensors(clean, out_path, metadata={"loftr_commit": LOFTR_COMMIT, "model": name})
    st_check = load_file(str(out_path), device="cpu")
    assert set(st_check.keys()) == set(clean.keys())
    for k in clean:
        assert torch.equal(st_check[k], clean[k])
    print(f"Exported {name} -> {out_path.name} ({len(clean)} tensors, sha256={digest})")


def to_whcb(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().float()


def to_2n(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().float()


def to_whc(t: torch.Tensor) -> torch.Tensor:
    return to_whcb(t)


def to_cn(t: torch.Tensor) -> torch.Tensor:
    assert t.shape[0] == 1
    return t[0].detach().cpu().contiguous().float()


def make_synthetic_image(h: int, w: int, c: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.35 * np.sin(xx * 0.17 + yy * 0.09)
        + 0.25 * np.cos(xx * 0.31 - yy * 0.23)
        + 0.20 * np.sin((xx - w * 0.4) ** 2 * 0.004 + (yy - h * 0.5) ** 2 * 0.004)
    )
    for ky, kx, amp in [(24, 32, 0.9), (48, 96, -0.8), (80, 64, 0.85), (h - 28, w - 36, 0.95), (h // 2, w // 3, -0.9)]:
        base += amp * np.exp(-((xx - kx) ** 2 + (yy - ky) ** 2) / 18.0)
    noise = rng.normal(0.0, 0.04, size=(h, w)).astype(np.float32)
    img0 = np.clip(0.5 + 0.35 * base + noise, 0.0, 1.0).astype(np.float32)
    if c == 1:
        return torch.from_numpy(img0[None, None, :, :])
    chans = [
        img0,
        np.clip(np.roll(img0, 1, axis=1) * 0.9 + 0.05, 0.0, 1.0).astype(np.float32),
        np.clip(np.roll(img0, -1, axis=0) * 0.85 + 0.08, 0.0, 1.0).astype(np.float32),
    ]
    return torch.from_numpy(np.stack(chans, axis=0)[None, :, :, :])


def rgb_to_gray(img: torch.Tensor) -> torch.Tensor:
    if img.shape[1] == 1:
        return img
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def shift_image(img: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    _, _, h, w = img.shape
    out = torch.zeros_like(img)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = img[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


def run_case(model, prefix: str, img_a: torch.Tensor, img_b: torch.Tensor, tensors: dict[str, torch.Tensor]) -> None:
    gray_a = rgb_to_gray(img_a)
    gray_b = rgb_to_gray(img_b)
    tensors[f"{prefix}_img_a"] = to_whcb(img_a)
    tensors[f"{prefix}_img_b"] = to_whcb(img_b)

    with torch.no_grad():
        (feat_c0, feat_f0) = model.backbone(gray_a)
        (feat_c1, feat_f1) = model.backbone(gray_b)
        tensors[f"{prefix}_feat_c0"] = to_whcb(feat_c0)
        tensors[f"{prefix}_feat_f0"] = to_whcb(feat_f0)

        data = {"image0": gray_a, "image1": gray_b}
        model(data)
        tensors[f"{prefix}_mconf"] = data["mconf"].detach().cpu().contiguous().float()
        tensors[f"{prefix}_coarse_idx_a"] = data["i_ids"].detach().cpu().contiguous().to(torch.int64)
        tensors[f"{prefix}_coarse_idx_b"] = data["j_ids"].detach().cpu().contiguous().to(torch.int64)
        tensors[f"{prefix}_mkpts0_f"] = to_2n(data["mkpts0_f"])
        tensors[f"{prefix}_mkpts1_f"] = to_2n(data["mkpts1_f"])

        # Also inspect post-coarse-transformer tokens
        bs = 1
        fc0_pe = model.pos_encoding(feat_c0).permute(0, 2, 3, 1).reshape(bs, -1, 256)
        fc1_pe = model.pos_encoding(feat_c1).permute(0, 2, 3, 1).reshape(bs, -1, 256)
        fc0_tf, fc1_tf = model.loftr_coarse(fc0_pe, fc1_pe, None, None)
        tensors[f"{prefix}_feat_c0_tf"] = to_cn(fc0_tf)
        tensors[f"{prefix}_feat_c1_tf"] = to_cn(fc1_tf)
        print(
            f"{prefix}: matches={data['mconf'].numel()}, "
            f"c0={tuple(feat_c0.shape)}, c1={tuple(feat_c1.shape)}, "
            f"mean_conf={float(data['mconf'].mean()) if data['mconf'].numel() > 0 else 0.0:.4f}"
        )


def main() -> None:
    install_shims()
    sys.path.insert(0, str(REF_DIR))
    from src.loftr import LoFTR, default_cfg  # type: ignore

    ckpt_path = DL_DIR / "loftr_outdoor.ckpt"
    assert ckpt_path.exists(), f"Missing {ckpt_path}"
    raw = load_verified_torch_checkpoint(ckpt_path, LOFTR_CKPT_SHA256)
    print(f"Verified source ckpt sha256 = {LOFTR_CKPT_SHA256}")
    sd = raw.get("state_dict", raw)
    # Strip any 'matcher.' prefix identically to LoFTR.load_state_dict
    clean_sd = {(k[8:] if k.startswith("matcher.") else k): v for k, v in sd.items()}
    export_clean_safetensors("loftr_outdoor", clean_sd, DL_DIR / "loftr_outdoor.safetensors")

    cfg = default_cfg
    print("Config: resolution =", cfg["resolution"], "temp_bug_fix =", cfg["coarse"]["temp_bug_fix"], "thr =", cfg["match_coarse"]["thr"])
    model = LoFTR(config=cfg)
    model.load_state_dict(clean_sd, strict=True)
    model.eval()

    golden: dict[str, torch.Tensor] = {}

    # Case 1: Grayscale 128x160 shifted pair
    img1_a = make_synthetic_image(128, 160, 1, seed=101)
    img1_b = shift_image(img1_a, dx=6, dy=-4)
    run_case(model, "loftr_case1", img1_a, img1_b, golden)

    # Case 2: Unequal-size RGB pair (128x192 vs 160x128 cropped/shifted)
    big_rgb = make_synthetic_image(176, 208, 3, seed=202)
    img2_a = big_rgb[:, :, 16:144, 8:200].contiguous()  # H=128, W=192
    img2_b = big_rgb[:, :, 8:168, 24:152].contiguous()  # H=160, W=128
    run_case(model, "loftr_case2", img2_a, img2_b, golden)

    # Case 3: Flat constant 96x96 -> 0 matches
    flat_a = torch.full((1, 1, 96, 96), 0.5, dtype=torch.float32)
    flat_b = torch.full((1, 1, 96, 96), 0.5, dtype=torch.float32)
    run_case(model, "loftr_case3", flat_a, flat_b, golden)

    golden_path = DL_DIR / "phase3a_golden.safetensors"
    golden_sha = save_deterministic_safetensors(golden, golden_path, metadata={"loftr_commit": LOFTR_COMMIT})
    print(f"Saved {golden_path.name} ({len(golden)} tensors, sha256={golden_sha})")


if __name__ == "__main__":
    main()
