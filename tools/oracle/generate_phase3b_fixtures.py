import hashlib
import importlib.util
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "roma_ref"
VERLAB_DIR = ROOT / "tools" / "oracle" / "verlab_ref"

ROMA_COMMIT = "77f8d68803526dcddfd9b7a46bc76125bdc25f15"
TINY_PY_URL = f"https://raw.githubusercontent.com/Parskatt/RoMa/{ROMA_COMMIT}/romatch/models/tiny.py"
TINY_PTH_URL = "https://github.com/Parskatt/storage/releases/download/roma/tiny_roma_v1_outdoor.pth"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def install_shims() -> None:
    if "romatch" not in sys.modules:
        romatch_mod = types.ModuleType("romatch")
        utils_mod = types.ModuleType("romatch.utils")
        kde_mod = types.ModuleType("romatch.utils.kde")
        kde_mod.kde = lambda *args, **kwargs: None
        utils_mod.kde = kde_mod
        romatch_mod.utils = utils_mod
        sys.modules["romatch"] = romatch_mod
        sys.modules["romatch.utils"] = utils_mod
        sys.modules["romatch.utils.kde"] = kde_mod


def load_tiny_module(path: Path):
    spec = importlib.util.spec_from_file_location("roma_tiny_ref", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def load_xfeat_module():
    sys.path.insert(0, str(VERLAB_DIR))
    from modules.model import XFeatModel  # type: ignore

    return XFeatModel()


def export_clean_safetensors(name: str, state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    clean = {}
    for k, v in sorted(state_dict.items()):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            if t.is_floating_point():
                t = t.float()
            clean[k] = t
    save_file(clean, str(out_path), metadata={"roma_commit": ROMA_COMMIT, "model": name})
    st_check = load_file(str(out_path), device="cpu")
    assert set(st_check.keys()) == set(clean.keys())
    for k in clean:
        assert torch.equal(st_check[k], clean[k])
    print(f"Exported {name} -> {out_path.name} ({len(clean)} tensors, sha256={sha256_file(out_path)})")


def make_synthetic_image(h: int, w: int, seed: int) -> torch.Tensor:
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
    chans = [
        img0,
        np.clip(np.roll(img0, 1, axis=1) * 0.9 + 0.05, 0.0, 1.0).astype(np.float32),
        np.clip(np.roll(img0, -1, axis=0) * 0.85 + 0.08, 0.0, 1.0).astype(np.float32),
    ]
    return torch.from_numpy(np.stack(chans, axis=0)[None, :, :, :])


def shift_image(img: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    _, _, h, w = img.shape
    out = torch.zeros_like(img)
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = img[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


def raw_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().float().clone()


def norm_to_1based_px(flow_hw2: torch.Tensor, hb: int, wb: int) -> torch.Tensor:
    # align_corners=False normalized [-1, 1] -> 1-based Julia pixels:
    # u_0based = 0.5 * ((u + 1) * wb - 1), u_1based = u_0based + 1 = 0.5 * ((u + 1) * wb + 1)
    x = 0.5 * ((flow_hw2[..., 0] + 1.0) * float(wb) + 1.0)
    y = 0.5 * ((flow_hw2[..., 1] + 1.0) * float(hb) + 1.0)
    return torch.stack([x, y], dim=-1).contiguous().float()


def run_case(model, prefix: str, img_a: torch.Tensor, img_b: torch.Tensor, tensors: dict[str, torch.Tensor], details: bool = False) -> None:
    _, _, ha, wa = img_a.shape
    _, _, hb, wb = img_b.shape
    tensors[f"{prefix}_img_a"] = raw_f32(img_a)
    tensors[f"{prefix}_img_b"] = raw_f32(img_b)

    with torch.no_grad():
        if details:
            im0_p, _, _ = model.preprocess_tensor(img_a)
            im1_p, _, _ = model.preprocess_tensor(img_b)
            x2_a, feats_a = model.forward_single(im0_p)
            x2_b, feats_b = model.forward_single(im1_p)
            corr = model.corr_volume(feats_a, feats_b)
            coarse_warp = model.pos_embed(corr)
            tensors[f"{prefix}_x2_a"] = raw_f32(x2_a)
            tensors[f"{prefix}_feats_a"] = raw_f32(feats_a)
            tensors[f"{prefix}_coarse_warp"] = raw_f32(coarse_warp)

        corresps = model.forward({"im_A": img_a, "im_B": img_b})
        if details:
            tensors[f"{prefix}_flow_8"] = raw_f32(corresps[8]["flow"])
            tensors[f"{prefix}_cert_8"] = raw_f32(corresps[8]["certainty"])
            tensors[f"{prefix}_flow_4"] = raw_f32(corresps[4]["flow"])
            tensors[f"{prefix}_cert_4"] = raw_f32(corresps[4]["certainty"])

        warp_norm, conf = model.match(img_a, img_b, batched=False)
        flow_b = warp_norm[:, :, 2:]  # [H0, W0, 2]
        warp_px = norm_to_1based_px(flow_b, hb, wb)
        tensors[f"{prefix}_warp_px"] = warp_px  # [H0, W0, 2] -> Julia reads (2, W0, H0)
        tensors[f"{prefix}_conf"] = raw_f32(conf)  # [H0, W0] -> Julia reads (W0, H0)
        print(
            f"{prefix}: shape_a=({ha},{wa}) shape_b=({hb},{wb}) "
            f"mean_conf={float(conf.mean()):.4f} max_conf={float(conf.max()):.4f}"
        )


def main() -> None:
    install_shims()
    tiny_py = fetch(TINY_PY_URL, REF_DIR / "romatch" / "models" / "tiny.py")
    tiny_mod = load_tiny_module(tiny_py)

    pth_path = fetch(TINY_PTH_URL, DL_DIR / "tiny_roma_v1_outdoor.pth")
    print(f"Source pth sha256 = {sha256_file(pth_path)}")
    sd = torch.load(pth_path, map_location="cpu", weights_only=False)
    print(f"Loaded {len(sd)} tensors; sample keys = {sorted(sd.keys())[:8]}")

    xfeat = load_xfeat_module()
    model = tiny_mod.TinyRoMa(xfeat=xfeat, freeze_xfeat=False, exact_softmax=False)
    model.load_state_dict(sd, strict=True)
    model.eval()

    model_exact = tiny_mod.TinyRoMa(xfeat=load_xfeat_module(), freeze_xfeat=False, exact_softmax=True)
    model_exact.load_state_dict(sd, strict=True)
    model_exact.eval()

    st_path = DL_DIR / "tiny_roma_v1_outdoor.safetensors"
    export_clean_safetensors("tiny_roma_v1_outdoor", model.state_dict(), st_path)

    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k]
        print(f"  {k}: {tuple(t.shape)} {t.dtype}")

    golden: dict[str, torch.Tensor] = {}

    # Case 1: RGB 128x160 shifted pair (32-divisible)
    img1_a = make_synthetic_image(128, 160, seed=301)
    img1_b = shift_image(img1_a, dx=6, dy=-4)
    run_case(model, "tiny_case1", img1_a, img1_b, golden, details=True)

    # Case 2: Unequal non-32-divisible RGB pair (137x195 vs 150x140)
    big = make_synthetic_image(180, 220, seed=402)
    img2_a = big[:, :, 12:149, 8:203].contiguous()   # 137 x 195
    img2_b = big[:, :, 4:154, 18:158].contiguous()   # 150 x 140
    run_case(model, "tiny_case2", img2_a, img2_b, golden, details=False)

    # Case 3: exact_softmax = True on Case 1 pair
    run_case(model_exact, "tiny_case3", img1_a, img1_b, golden, details=True)

    golden_path = DL_DIR / "phase3b_golden.safetensors"
    save_file(golden, str(golden_path), metadata={"roma_commit": ROMA_COMMIT})
    print(f"Saved {golden_path.name} ({len(golden)} tensors, sha256={sha256_file(golden_path)})")


if __name__ == "__main__":
    main()
