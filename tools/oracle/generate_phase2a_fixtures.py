import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from _safetensors_io import load_verified_torch_checkpoint, save_deterministic_safetensors, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "lightglue_ref"

LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"
BASE_RAW_URL = f"https://raw.githubusercontent.com/cvg/LightGlue/{LIGHTGLUE_COMMIT}"
RELEASE_BASE = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"

WEIGHT_URLS = {
    "superpoint": f"{RELEASE_BASE}/superpoint_v1.pth",
    "lightglue_superpoint": f"{RELEASE_BASE}/superpoint_lightglue.pth",
    "lightglue_aliked": f"{RELEASE_BASE}/aliked_lightglue.pth",
}

WEIGHT_SHA256 = {
    "superpoint": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    "lightglue_superpoint": "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a",
    "lightglue_aliked": "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
}

METADATA_KEY_ORDERS = {
    "superpoint": ("model", "lightglue_commit"),
    "lightglue_aliked": ("model", "lightglue_commit"),
    "lightglue_superpoint": ("lightglue_commit", "model"),
}

REF_FILES = {
    "lightglue/superpoint.py": f"{BASE_RAW_URL}/lightglue/superpoint.py",
    "lightglue/lightglue.py": f"{BASE_RAW_URL}/lightglue/lightglue.py",
    "lightglue/utils.py": f"{BASE_RAW_URL}/lightglue/utils.py",
    "LICENSE": f"{BASE_RAW_URL}/LICENSE",
    "README.md": f"{BASE_RAW_URL}/README.md",
}


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def install_lightglue_shims() -> None:
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = types.ModuleType("cv2")
    if "kornia" not in sys.modules:
        kornia_mod = types.ModuleType("kornia")
        color_mod = types.ModuleType("kornia.color")

        def rgb_to_grayscale(image: torch.Tensor) -> torch.Tensor:
            r, g, b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
            return 0.299 * r + 0.587 * g + 0.114 * b

        color_mod.rgb_to_grayscale = rgb_to_grayscale
        kornia_mod.color = color_mod
        sys.modules["kornia"] = kornia_mod
        sys.modules["kornia.color"] = color_mod


def export_clean_safetensors(name: str, state_dict: dict[str, torch.Tensor], out_path: Path) -> None:
    clean = {}
    for k, v in sorted(state_dict.items()):
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous()
            if t.is_floating_point():
                t = t.float()
            clean[k] = t
    meta_vals = {"model": name, "lightglue_commit": LIGHTGLUE_COMMIT}
    key_order = METADATA_KEY_ORDERS.get(name, ("model", "lightglue_commit"))
    metadata = {k: meta_vals[k] for k in key_order}
    digest = save_deterministic_safetensors(clean, out_path, metadata=metadata)
    st_check = load_file(str(out_path), device="cpu")
    assert set(st_check.keys()) == set(clean.keys())
    for k in clean:
        assert torch.equal(st_check[k], clean[k])
    print(f"Exported {name} -> {out_path.name} ({len(clean)} tensors, sha256={digest})")
    for k in sorted(clean.keys()):
        print(f"  {k}: {tuple(clean[k].shape)} {clean[k].dtype}")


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


def shift_image(img: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    _, _, h, w = img.shape
    out = torch.zeros_like(img)
    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)
    out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = img[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


def capture_superpoint_stages(model, image: torch.Tensor, simple_nms_fn) -> dict[str, torch.Tensor]:
    if image.shape[1] == 3:
        image = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
    x = model.relu(model.conv1a(image))
    x = model.relu(model.conv1b(x))
    x = model.pool(x)
    x = model.relu(model.conv2a(x))
    x = model.relu(model.conv2b(x))
    x = model.pool(x)
    x = model.relu(model.conv3a(x))
    x = model.relu(model.conv3b(x))
    x = model.pool(x)
    x = model.relu(model.conv4a(x))
    x = model.relu(model.conv4b(x))

    cPa = model.relu(model.convPa(x))
    logits = model.convPb(cPa)
    scores = F.softmax(logits, 1)[:, :-1]
    b, _, h, w = scores.shape
    scores = scores.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
    dense_scores = scores.permute(0, 1, 3, 2, 4).reshape(b, 1, h * 8, w * 8)

    nms_scores = simple_nms_fn(dense_scores.squeeze(1), model.conf.nms_radius).unsqueeze(1)
    if model.conf.remove_borders:
        pad = model.conf.remove_borders
        nms_scores[:, :, :pad, :] = -1
        nms_scores[:, :, :, :pad] = -1
        nms_scores[:, :, -pad:, :] = -1
        nms_scores[:, :, :, -pad:] = -1

    cDa = model.relu(model.convDa(x))
    dense_descs = F.normalize(model.convDb(cDa), p=2, dim=1)
    return {
        "dense_scores": dense_scores.contiguous().float(),
        "nms_scores": nms_scores.contiguous().float(),
        "dense_descs": dense_descs.contiguous().float(),
    }


def make_synthetic_aliked_pair(w: int = 160, h: int = 128, m: int = 96, n: int = 84, seed: int = 7):
    rng = np.random.default_rng(seed)
    shared = 56
    kpts0_shared = rng.uniform([8.0, 8.0], [w - 24.0, h - 20.0], size=(shared, 2)).astype(np.float32)
    shift = np.array([10.0, -6.0], dtype=np.float32) + rng.normal(0.0, 0.25, size=(shared, 2)).astype(np.float32)
    kpts1_shared = kpts0_shared + shift

    raw_desc_shared = rng.normal(0.0, 1.0, size=(shared, 128)).astype(np.float32)
    desc0_shared = raw_desc_shared / np.linalg.norm(raw_desc_shared, axis=1, keepdims=True)
    desc1_noisy = raw_desc_shared + rng.normal(0.0, 0.05, size=(shared, 128)).astype(np.float32)
    desc1_shared = desc1_noisy / np.linalg.norm(desc1_noisy, axis=1, keepdims=True)

    kpts0_extra = rng.uniform([8.0, 8.0], [w - 8.0, h - 8.0], size=(m - shared, 2)).astype(np.float32)
    kpts1_extra = rng.uniform([8.0, 8.0], [w - 8.0, h - 8.0], size=(n - shared, 2)).astype(np.float32)
    d0_e = rng.normal(0.0, 1.0, size=(m - shared, 128)).astype(np.float32)
    d0_e /= np.linalg.norm(d0_e, axis=1, keepdims=True)
    d1_e = rng.normal(0.0, 1.0, size=(n - shared, 128)).astype(np.float32)
    d1_e /= np.linalg.norm(d1_e, axis=1, keepdims=True)

    kpts0 = np.concatenate([kpts0_shared, kpts0_extra], axis=0)
    kpts1 = np.concatenate([kpts1_shared, kpts1_extra], axis=0)
    descs0 = np.concatenate([desc0_shared, d0_e], axis=0)
    descs1 = np.concatenate([desc1_shared, d1_e], axis=0)

    perm0 = rng.permutation(m)
    perm1 = rng.permutation(n)
    return (
        torch.from_numpy(kpts0[perm0])[None],
        torch.from_numpy(descs0[perm0])[None],
        torch.from_numpy(kpts1[perm1])[None],
        torch.from_numpy(descs1[perm1])[None],
    )


def run_lightglue_full_stages(lg, k0, d0, size0, k1, d1, size1):
    from lightglue.lightglue import filter_matches, normalize_keypoints

    nk0 = normalize_keypoints(k0, size0).clone()
    nk1 = normalize_keypoints(k1, size1).clone()
    desc0 = lg.input_proj(d0.detach().contiguous())
    desc1 = lg.input_proj(d1.detach().contiguous())
    enc0 = lg.posenc(nk0)
    enc1 = lg.posenc(nk1)

    desc0_l0, desc1_l0 = lg.transformers[0](desc0.clone(), desc1.clone(), enc0, enc1)
    d0_cur, d1_cur = desc0, desc1
    for layer in lg.transformers:
        d0_cur, d1_cur = layer(d0_cur, d1_cur, enc0, enc1)
    log_assign, _ = lg.log_assignment[-1](d0_cur, d1_cur)
    m0, m1, ms0, _ = filter_matches(log_assign, lg.conf.filter_threshold)
    valid = m0[0] > -1
    idx_a = torch.where(valid)[0]
    idx_b = m0[0][valid]
    scores = ms0[0][valid]
    return {
        "nkpts0": nk0[0].contiguous().float(),
        "nkpts1": nk1[0].contiguous().float(),
        "pos0_cos": enc0[0, 0, 0, :, 0::2].contiguous().float(),
        "pos0_sin": enc0[1, 0, 0, :, 0::2].contiguous().float(),
        "layer0_desc0": desc0_l0[0].contiguous().float(),
        "layer0_desc1": desc1_l0[0].contiguous().float(),
        "final_desc0": d0_cur[0].contiguous().float(),
        "final_desc1": d1_cur[0].contiguous().float(),
        "log_assignment": log_assign[0].T.contiguous().float(),
        "matches0": m0[0].to(torch.int32).contiguous(),
        "mscores0": ms0[0].contiguous().float(),
        "idx_a": idx_a.to(torch.int32).contiguous(),
        "idx_b": idx_b.to(torch.int32).contiguous(),
        "scores": scores.contiguous().float(),
        "stop_layer": torch.tensor([len(lg.transformers)], dtype=torch.int32),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    for rel, url in REF_FILES.items():
        fetch(url, REF_DIR / rel)

    install_lightglue_shims()
    sys.path.insert(0, str(REF_DIR))
    from lightglue.lightglue import LightGlue  # type: ignore
    from lightglue.superpoint import SuperPoint, simple_nms  # type: ignore

    sp_pth = fetch(WEIGHT_URLS["superpoint"], DL_DIR / "superpoint_v1.pth")
    lg_sp_pth = fetch(WEIGHT_URLS["lightglue_superpoint"], DL_DIR / "superpoint_lightglue.pth")
    lg_al_pth = fetch(WEIGHT_URLS["lightglue_aliked"], DL_DIR / "aliked_lightglue.pth")

    for tag, p in [("superpoint_v1.pth", sp_pth), ("superpoint_lightglue.pth", lg_sp_pth), ("aliked_lightglue.pth", lg_al_pth)]:
        print(f"Source {tag} sha256 = {sha256_file(p)}")

    # Build models loading local downloaded weights instead of triggering hub download again
    sp_sd = load_verified_torch_checkpoint(sp_pth, WEIGHT_SHA256["superpoint"])
    sp = SuperPoint.__new__(SuperPoint)
    torch.nn.Module.__init__(sp)
    sp.conf = types.SimpleNamespace(
        origin="center",
        descriptor_dim=256,
        nms_radius=4,
        max_num_keypoints=2048,
        detection_threshold=0.005,
        remove_borders=4,
    )
    sp.relu = torch.nn.ReLU(inplace=True)
    sp.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
    c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
    sp.conv1a = torch.nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
    sp.conv1b = torch.nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
    sp.conv2a = torch.nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
    sp.conv2b = torch.nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
    sp.conv3a = torch.nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
    sp.conv3b = torch.nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
    sp.conv4a = torch.nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
    sp.conv4b = torch.nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
    sp.convPa = torch.nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
    sp.convPb = torch.nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
    sp.convDa = torch.nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
    sp.convDb = torch.nn.Conv2d(c5, 256, kernel_size=1, stride=1, padding=0)
    sp.load_state_dict(sp_sd, strict=True)
    sp.eval()

    def build_lg(features: str, sd_path: Path, expected_sha256: str, depth_conf: float, width_conf: float):
        lg = LightGlue(
            features=None,
            input_dim=256 if features == "superpoint" else 128,
            descriptor_dim=256,
            n_layers=9,
            num_heads=4,
            flash=False,
            depth_confidence=depth_conf,
            width_confidence=width_conf,
            filter_threshold=0.1,
        )
        sd = load_verified_torch_checkpoint(sd_path, expected_sha256)
        for i in range(lg.conf.n_layers):
            sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn"): v for k, v in sd.items()}
            sd = {k.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
        missing, unexpected = lg.load_state_dict(sd, strict=False)
        print(f"LightGlue({features}) loaded: missing={missing}, unexpected={unexpected}")
        return lg.eval()

    lg_sp_full = build_lg("superpoint", lg_sp_pth, WEIGHT_SHA256["lightglue_superpoint"], -1.0, -1.0)
    lg_sp_adapt = build_lg("superpoint", lg_sp_pth, WEIGHT_SHA256["lightglue_superpoint"], 0.95, 0.99)
    lg_al_full = build_lg("aliked", lg_al_pth, WEIGHT_SHA256["lightglue_aliked"], -1.0, -1.0)
    lg_al_adapt = build_lg("aliked", lg_al_pth, WEIGHT_SHA256["lightglue_aliked"], 0.95, 0.99)

    export_clean_safetensors("superpoint", sp.state_dict(), DL_DIR / "superpoint.safetensors")
    export_clean_safetensors("lightglue_superpoint", lg_sp_full.state_dict(), DL_DIR / "lightglue_superpoint.safetensors")
    export_clean_safetensors("lightglue_aliked", lg_al_full.state_dict(), DL_DIR / "lightglue_aliked.safetensors")

    fixtures: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        # SuperPoint Case 1: Grayscale 128x160 pair
        g_a = make_synthetic_image(128, 160, 1, seed=42)
        g_b = shift_image(g_a, dx=12, dy=-7)
        fixtures["sp_case1_img_a"] = g_a.contiguous()
        fixtures["sp_case1_img_b"] = g_b.contiguous()
        for k, v in capture_superpoint_stages(sp, g_a, simple_nms).items():
            fixtures[f"sp_case1_{k}_a"] = v

        sp_a = sp({"image": g_a})
        sp_b = sp({"image": g_b})
        fixtures["sp_case1_kpts_a"] = sp_a["keypoints"][0].contiguous().float()
        fixtures["sp_case1_scores_a"] = sp_a["keypoint_scores"][0].contiguous().float()
        fixtures["sp_case1_descs_a"] = sp_a["descriptors"][0].contiguous().float()
        fixtures["sp_case1_kpts_b"] = sp_b["keypoints"][0].contiguous().float()
        fixtures["sp_case1_scores_b"] = sp_b["keypoint_scores"][0].contiguous().float()
        fixtures["sp_case1_descs_b"] = sp_b["descriptors"][0].contiguous().float()

        # SuperPoint Case 2: Odd non-square RGB 137x195x3
        rgb_a = make_synthetic_image(137, 195, 3, seed=123)
        fixtures["sp_case2_img_a"] = rgb_a.contiguous()
        sp2_a = sp({"image": rgb_a})
        fixtures["sp_case2_kpts_a"] = sp2_a["keypoints"][0].contiguous().float()
        fixtures["sp_case2_scores_a"] = sp2_a["keypoint_scores"][0].contiguous().float()
        fixtures["sp_case2_descs_a"] = sp2_a["descriptors"][0].contiguous().float()

        # SuperPoint Case 3: Flat constant image 96x96
        flat = torch.full((1, 1, 96, 96), 0.5, dtype=torch.float32)
        fixtures["sp_case3_flat"] = flat
        sp3 = sp({"image": flat})
        fixtures["sp_case3_kpts"] = sp3["keypoints"][0].contiguous().float()

        # LightGlue-SuperPoint on sp_case1
        sz1 = torch.tensor([[160.0, 128.0]], dtype=torch.float32)
        for k, v in run_lightglue_full_stages(
            lg_sp_full, sp_a["keypoints"], sp_a["descriptors"], sz1, sp_b["keypoints"], sp_b["descriptors"], sz1
        ).items():
            fixtures[f"lg_sp_full_{k}"] = v

        out_sp_adapt = lg_sp_adapt(
            {
                "image0": {"keypoints": sp_a["keypoints"], "descriptors": sp_a["descriptors"], "image_size": sz1},
                "image1": {"keypoints": sp_b["keypoints"], "descriptors": sp_b["descriptors"], "image_size": sz1},
            }
        )
        fixtures["lg_sp_adapt_stop_layer"] = torch.tensor([out_sp_adapt["stop"]], dtype=torch.int32)
        fixtures["lg_sp_adapt_idx_a"] = out_sp_adapt["matches"][0][:, 0].to(torch.int32).contiguous()
        fixtures["lg_sp_adapt_idx_b"] = out_sp_adapt["matches"][0][:, 1].to(torch.int32).contiguous()
        fixtures["lg_sp_adapt_scores"] = out_sp_adapt["scores"][0].contiguous().float()
        fixtures["lg_sp_adapt_matches0"] = out_sp_adapt["matches0"][0].to(torch.int32).contiguous()
        fixtures["lg_sp_adapt_mscores0"] = out_sp_adapt["matching_scores0"][0].contiguous().float()
        fixtures["lg_sp_adapt_prune0"] = out_sp_adapt["prune0"][0].to(torch.int32).contiguous()
        fixtures["lg_sp_adapt_prune1"] = out_sp_adapt["prune1"][0].to(torch.int32).contiguous()

        # LightGlue-ALIKED on deterministic 128-D features (128x160)
        ak0, ad0, ak1, ad1 = make_synthetic_aliked_pair(160, 128, m=96, n=84, seed=7)
        fixtures["lg_al_kpts0"] = ak0[0].contiguous().float()
        fixtures["lg_al_descs0"] = ad0[0].contiguous().float()
        fixtures["lg_al_kpts1"] = ak1[0].contiguous().float()
        fixtures["lg_al_descs1"] = ad1[0].contiguous().float()
        for k, v in run_lightglue_full_stages(lg_al_full, ak0, ad0, sz1, ak1, ad1, sz1).items():
            fixtures[f"lg_al_full_{k}"] = v
        out_al_adapt = lg_al_adapt(
            {
                "image0": {"keypoints": ak0, "descriptors": ad0, "image_size": sz1},
                "image1": {"keypoints": ak1, "descriptors": ad1, "image_size": sz1},
            }
        )
        fixtures["lg_al_adapt_stop_layer"] = torch.tensor([out_al_adapt["stop"]], dtype=torch.int32)
        fixtures["lg_al_adapt_idx_a"] = out_al_adapt["matches"][0][:, 0].to(torch.int32).contiguous()
        fixtures["lg_al_adapt_idx_b"] = out_al_adapt["matches"][0][:, 1].to(torch.int32).contiguous()
        fixtures["lg_al_adapt_scores"] = out_al_adapt["scores"][0].contiguous().float()

    golden_path = DL_DIR / "phase2a_golden.safetensors"
    save_deterministic_safetensors(fixtures, golden_path, metadata={"torch_version": torch.__version__, "lightglue_commit": LIGHTGLUE_COMMIT})
    print(f"Saved golden fixtures -> {golden_path} ({len(fixtures)} tensors)")
    print(
        f"Summary: sp1_kpts={fixtures['sp_case1_kpts_a'].shape[0]}, "
        f"sp2_kpts={fixtures['sp_case2_kpts_a'].shape[0]}, "
        f"sp3_kpts={fixtures['sp_case3_kpts'].shape[0]}, "
        f"lg_sp_full={fixtures['lg_sp_full_idx_a'].shape[0]} (stop={fixtures['lg_sp_full_stop_layer'].item()}), "
        f"lg_sp_adapt={fixtures['lg_sp_adapt_idx_a'].shape[0]} (stop={fixtures['lg_sp_adapt_stop_layer'].item()}), "
        f"lg_al_full={fixtures['lg_al_full_idx_a'].shape[0]} (stop={fixtures['lg_al_full_stop_layer'].item()}), "
        f"lg_al_adapt={fixtures['lg_al_adapt_idx_a'].shape[0]} (stop={fixtures['lg_al_adapt_stop_layer'].item()})"
    )


if __name__ == "__main__":
    main()
