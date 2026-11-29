import hashlib
import os
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "roma_ref"

ROMA_COMMIT = "77f8d68803526dcddfd9b7a46bc76125bdc25f15"
ROMA_OUTDOOR_URL = "https://github.com/Parskatt/storage/releases/download/roma/roma_outdoor.pth"
DINOV2_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth"

ROMA_FILES = [
    "romatch/__init__.py",
    "romatch/models/__init__.py",
    "romatch/models/encoders.py",
    "romatch/models/matcher.py",
    "romatch/models/tiny.py",
    "romatch/models/model_zoo/__init__.py",
    "romatch/models/model_zoo/roma_models.py",
    "romatch/models/transformer/__init__.py",
    "romatch/models/transformer/dinov2.py",
    "romatch/models/transformer/layers/__init__.py",
    "romatch/models/transformer/layers/attention.py",
    "romatch/models/transformer/layers/block.py",
    "romatch/models/transformer/layers/dino_head.py",
    "romatch/models/transformer/layers/drop_path.py",
    "romatch/models/transformer/layers/layer_scale.py",
    "romatch/models/transformer/layers/mlp.py",
    "romatch/models/transformer/layers/patch_embed.py",
    "romatch/models/transformer/layers/swiglu_ffn.py",
    "romatch/utils/__init__.py",
    "romatch/utils/local_correlation.py",
    "romatch/utils/transforms.py",
    "romatch/utils/utils.py",
]

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch_github_file(rel_path: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    url = f"https://api.github.com/repos/Parskatt/RoMa/contents/{rel_path}?ref={ROMA_COMMIT}"
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/vnd.github.raw+json", "User-Agent": "NeuralFeatures-Oracle"},
    )
    print(f"Fetching {rel_path} -> {dest}")
    with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
        out.write(resp.read())
    return dest


def fetch_binary(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (NeuralFeatures-Oracle)"})
        with urllib.request.urlopen(req) as resp, dest.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
    return dest


def install_shims() -> None:
    if "loguru" not in sys.modules:
        loguru_mod = types.ModuleType("loguru")
        class _Logger:
            def info(self, *a, **kw): pass
            def warning(self, *a, **kw): pass
            def debug(self, *a, **kw): pass
        loguru_mod.logger = _Logger()
        sys.modules["loguru"] = loguru_mod

    for name in ("cv2", "kornia", "kornia.augmentation", "kornia.geometry", "kornia.geometry.transform"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "kornia.augmentation":
                mod.RandomPerspective = object
                mod.RandomErasing = object
            if name == "kornia.geometry.transform":
                mod.warp_perspective = lambda *a, **kw: None
            sys.modules[name] = mod

    kde_mod = types.ModuleType("romatch.utils.kde")
    kde_mod.kde = lambda *args, **kwargs: None
    sys.modules["romatch.utils.kde"] = kde_mod


def load_roma_outdoor_cpu(roma_weights: dict, dinov2_weights: dict, coarse_res=(112, 140), upsample_res=(160, 200), upsample_preds=True, symmetric=False):
    from romatch.models.model_zoo.roma_models import roma_model

    model = roma_model(
        resolution=coarse_res,
        upsample_preds=upsample_preds,
        weights=roma_weights,
        dinov2_weights=dinov2_weights,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        symmetric=symmetric,
        use_custom_corr=False,
        upsample_res=upsample_res,
    )
    model.eval()
    model.encoder.dinov2_vitl14[0] = model.encoder.dinov2_vitl14[0].float().eval()
    return model


def export_merged_safetensors(roma_sd: dict, dino_sd: dict, out_path: Path, meta: dict) -> None:
    clean = {}
    for k, v in roma_sd.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            clean[k] = t.float() if t.is_floating_point() else t
    for k, v in dino_sd.items():
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            clean[f"dinov2.{k}"] = t.float() if t.is_floating_point() else t
    clean = dict(sorted(clean.items()))
    save_file(clean, str(out_path), metadata=meta)
    print(f"Saved merged SafeTensors -> {out_path.name} ({len(clean)} tensors, sha256={sha256_file(out_path)})")


def make_synthetic_image(h: int, w: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.35 * np.sin(xx * 0.17 + yy * 0.09)
        + 0.25 * np.cos(xx * 0.31 - yy * 0.23)
        + 0.20 * np.sin((xx - w * 0.4) ** 2 * 0.004 + (yy - h * 0.5) ** 2 * 0.004)
    )
    for ky, kx, amp in [(24, 32, 0.9), (48, 96, -0.8), (80, 64, 0.85), (h - 24, w - 30, 0.95), (h // 2, w // 3, -0.9)]:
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


def preprocess(img: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    _, _, h, w = img.shape
    x = img if (h, w) == size else F.interpolate(img, size=size, mode="bicubic", align_corners=False)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def raw_f32(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().contiguous().float().clone()


def norm_to_1based_px(flow_hw2: torch.Tensor, hb: int, wb: int) -> torch.Tensor:
    x = 0.5 * ((flow_hw2[..., 0] + 1.0) * float(wb) + 1.0)
    y = 0.5 * ((flow_hw2[..., 1] + 1.0) * float(hb) + 1.0)
    return torch.stack([x, y], dim=-1).contiguous().float()


def main() -> None:
    for rel in ROMA_FILES:
        fetch_github_file(rel, REF_DIR / rel)

    sys.path.insert(0, str(REF_DIR))
    install_shims()

    roma_pth = fetch_binary(ROMA_OUTDOOR_URL, DL_DIR / "roma_outdoor.pth")
    dino_pth = fetch_binary(DINOV2_URL, DL_DIR / "dinov2_vitl14_pretrain.pth")
    roma_sha = sha256_file(roma_pth)
    dino_sha = sha256_file(dino_pth)
    print(f"roma_outdoor.pth sha256 = {roma_sha}")
    print(f"dinov2_vitl14_pretrain.pth sha256 = {dino_sha}")

    roma_sd = torch.load(roma_pth, map_location="cpu", weights_only=False)
    dino_sd = torch.load(dino_pth, map_location="cpu", weights_only=False)

    st_path = DL_DIR / "roma_outdoor.safetensors"
    export_merged_safetensors(
        roma_sd,
        dino_sd,
        st_path,
        {"roma_commit": ROMA_COMMIT, "roma_outdoor_sha256": roma_sha, "dinov2_sha256": dino_sha},
    )

    from romatch.utils.utils import cls_to_flow_refine

    golden: dict[str, torch.Tensor] = {}

    # Case 1: Rectangular coarse_only 112x140 (8x10 DINOv2 patches)
    torch.set_float32_matmul_precision("highest")
    model_c = load_roma_outdoor_cpu(roma_sd, dino_sd, coarse_res=(112, 140), upsample_res=(160, 200), upsample_preds=False, symmetric=False)
    model_sym = load_roma_outdoor_cpu(roma_sd, dino_sd, coarse_res=(112, 140), upsample_res=(160, 200), upsample_preds=False, symmetric=True)

    img1_a = make_synthetic_image(112, 140, seed=501)
    img1_b = shift_image(img1_a, dx=5, dy=-3)
    in1_a = preprocess(img1_a, (112, 140))
    in1_b = preprocess(img1_b, (112, 140))
    golden["roma_case1_img_a"] = raw_f32(img1_a)
    golden["roma_case1_img_b"] = raw_f32(img1_b)
    golden["roma_case1_in_a"] = raw_f32(in1_a)
    golden["roma_case1_in_b"] = raw_f32(in1_b)

    with torch.inference_mode():
        pyr_a = model_c.encoder(in1_a, upsample=False)
        pyr_b = model_c.encoder(in1_b, upsample=False)
        golden["roma_case1_dinov2_a"] = raw_f32(pyr_a[16])
        for s in (1, 2, 4, 8):
            golden[f"roma_case1_vgg_a_{s}"] = raw_f32(pyr_a[s])
            golden[f"roma_case1_proj_a_{s}"] = raw_f32(model_c.decoder.proj[str(s)](pyr_a[s]))
        golden["roma_case1_proj_a_16"] = raw_f32(model_c.decoder.proj["16"](pyr_a[16]))

        f1_16 = model_c.decoder.proj["16"](pyr_a[16])
        f2_16 = model_c.decoder.proj["16"](pyr_b[16])
        gp_16 = model_c.decoder.gps["16"](f1_16, f2_16)
        golden["roma_case1_gp_16"] = raw_f32(gp_16)

        gm_cls, gm_cert, _ = model_c.decoder.embedding_decoder(gp_16, f1_16, None, "16")
        cls_flow_16 = cls_to_flow_refine(gm_cls).permute(0, 3, 1, 2)
        golden["roma_case1_cls_flow_16"] = raw_f32(cls_flow_16)
        golden["roma_case1_cls_cert_16"] = raw_f32(gm_cert)

        # Exact scale_factor used by RegressionMatcher.match: sqrt(hs * ws / 560^2)
        corresps = model_c({"im_A": in1_a, "im_B": in1_b}, batched=True, scale_factor=float(np.sqrt(112 * 140 / (560 ** 2))))
        for s in (16, 8, 4, 2, 1):
            golden[f"roma_case1_flow_{s}"] = raw_f32(corresps[s]["flow"])
            if s in (16, 1):
                golden[f"roma_case1_cert_{s}"] = raw_f32(corresps[s]["certainty"])

        warp_c, conf_c = model_c.match(in1_a, in1_b, batched=True)
        warp_sym, conf_sym = model_sym.match(in1_a, in1_b, batched=True)
        sym_diff_warp = float((warp_c[:, :, :, 2:] - warp_sym[:, :, :140, 2:]).abs().max())
        sym_diff_conf = float((conf_c - conf_sym[:, :, :140]).abs().max())
        print(f"Case1 one-way vs symmetric A->B diff: warp={sym_diff_warp:.2e}, conf={sym_diff_conf:.2e}")
        assert sym_diff_warp < 5e-6 and sym_diff_conf < 5e-6

        golden["roma_case1_warp_px"] = norm_to_1based_px(warp_c[0, :, :, 2:], 112, 140)
        golden["roma_case1_conf"] = raw_f32(conf_c[0])
        print(f"roma_case1 (coarse 112x140): mean_conf={float(conf_c.mean()):.4f} max_conf={float(conf_c.max()):.4f}")

    # Case 2: Two-pass upsample=True (160x200 input, 112x140 coarse -> 160x200 upsample)
    model_u = load_roma_outdoor_cpu(roma_sd, dino_sd, coarse_res=(112, 140), upsample_res=(160, 200), upsample_preds=True, symmetric=False)
    img2_a = make_synthetic_image(160, 200, seed=602)
    img2_b = shift_image(img2_a, dx=7, dy=-5)
    in2_a_c = preprocess(img2_a, (112, 140))
    in2_b_c = preprocess(img2_b, (112, 140))
    in2_a_u = preprocess(img2_a, (160, 200))
    in2_b_u = preprocess(img2_b, (160, 200))
    golden["roma_case2_img_a"] = raw_f32(img2_a)
    golden["roma_case2_img_b"] = raw_f32(img2_b)

    with torch.inference_mode():
        warp_u, conf_u = model_u.match(in2_a_c, in2_b_c, im_A_high_res=in2_a_u, im_B_high_res=in2_b_u, batched=True)
        golden["roma_case2_warp_px"] = norm_to_1based_px(warp_u[0, :, :, 2:], 160, 200)
        golden["roma_case2_conf"] = raw_f32(conf_u[0])
        print(f"roma_case2 (upsample 112x140->160x200): mean_conf={float(conf_u.mean()):.4f} max_conf={float(conf_u.max()):.4f}")

    # Case 3: Unequal arbitrary sizes (137x195 vs 150x140), coarse_only (112x140)
    big = make_synthetic_image(180, 220, seed=703)
    img3_a = big[:, :, 12:149, 8:203].contiguous()   # 137 x 195
    img3_b = big[:, :, 4:154, 18:158].contiguous()   # 150 x 140
    in3_a = preprocess(img3_a, (112, 140))
    in3_b = preprocess(img3_b, (112, 140))
    golden["roma_case3_img_a"] = raw_f32(img3_a)
    golden["roma_case3_img_b"] = raw_f32(img3_b)

    with torch.inference_mode():
        warp_3, conf_3 = model_c.match(in3_a, in3_b, batched=True)
        golden["roma_case3_warp_px"] = norm_to_1based_px(warp_3[0, :, :, 2:], 150, 140)
        golden["roma_case3_conf"] = raw_f32(conf_3[0])
        print(f"roma_case3 (137x195 vs 150x140 @ 112x140): mean_conf={float(conf_3.mean()):.4f} max_conf={float(conf_3.max()):.4f}")

    golden_path = DL_DIR / "phase3c_golden.safetensors"
    save_file(golden, str(golden_path), metadata={"roma_commit": ROMA_COMMIT})
    print(f"Saved {golden_path.name} ({len(golden)} tensors, sha256={sha256_file(golden_path)})")


if __name__ == "__main__":
    main()
