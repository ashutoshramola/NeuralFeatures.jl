import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "verlab_ref"

VERLAB_COMMIT = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
XFEAT_PT_URL = f"https://raw.githubusercontent.com/verlab/accelerated_features/{VERLAB_COMMIT}/weights/xfeat.pt"
XFEAT_ST_URL = "https://huggingface.co/kornia/xfeat/resolve/main/xfeat.safetensors"

XFEAT_PT_SHA256 = "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"
XFEAT_ST_SHA256 = "d094564230ecab7d3984c0fae055dce9e80050c0fd2fdcf96b165576af5e8571"

REF_FILES = {
    "model.py": f"https://raw.githubusercontent.com/verlab/accelerated_features/{VERLAB_COMMIT}/modules/model.py",
    "xfeat.py": f"https://raw.githubusercontent.com/verlab/accelerated_features/{VERLAB_COMMIT}/modules/xfeat.py",
    "interpolator.py": f"https://raw.githubusercontent.com/verlab/accelerated_features/{VERLAB_COMMIT}/modules/interpolator.py",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, expected_sha256: str | None = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    if expected_sha256 is not None:
        actual = sha256_file(dest)
        if actual != expected_sha256:
            raise RuntimeError(f"SHA256 mismatch for {dest}: expected {expected_sha256}, got {actual}")
    return dest


def verify_checkpoints(pt_path: Path, st_path: Path) -> None:
    pt_sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    st_sd = load_file(str(st_path), device="cpu")

    pt_keys = set(pt_sd.keys())
    st_keys = set(st_sd.keys())
    if pt_keys != st_keys:
        raise RuntimeError(f"Key mismatch! pt-st={pt_keys - st_keys}, st-pt={st_keys - pt_keys}")

    print(f"Verified {len(st_keys)} checkpoint tensors (exact key & byte parity between xfeat.pt and xfeat.safetensors):")
    for k in sorted(st_keys):
        t_pt = pt_sd[k]
        t_st = st_sd[k]
        if t_pt.dtype != t_st.dtype or t_pt.shape != t_st.shape or not torch.equal(t_pt, t_st):
            raise RuntimeError(f"Tensor mismatch on {k}: pt=({t_pt.dtype}, {tuple(t_pt.shape)}) st=({t_st.dtype}, {tuple(t_st.shape)})")
        print(f"  {k}: dtype={t_st.dtype}, shape={tuple(t_st.shape)}")


def make_synthetic_image(h: int, w: int, c: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.35 * np.sin(xx * 0.17 + yy * 0.09)
        + 0.25 * np.cos(xx * 0.31 - yy * 0.23)
        + 0.20 * np.sin((xx - w * 0.4) ** 2 * 0.004 + (yy - h * 0.5) ** 2 * 0.004)
    )
    # Add localized corner/blob patterns for strong keypoints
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
    _, c, h, w = img.shape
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


def capture_stages(model, x_in: torch.Tensor):
    x_pre, rh, rw = model.preprocess_tensor(x_in)
    norm_x = model.net.norm(x_pre.mean(dim=1, keepdim=True))
    x1 = model.net.block1(norm_x)
    x1_skip = x1 + model.net.skip1(norm_x)
    x2 = model.net.block2(x1_skip)
    x3 = model.net.block3(x2)
    x4 = model.net.block4(x3)
    x5 = model.net.block5(x4)
    up4 = F.interpolate(x4, size=(x3.shape[2], x3.shape[3]), mode="bilinear", align_corners=False)
    up5 = F.interpolate(x5, size=(x3.shape[2], x3.shape[3]), mode="bilinear", align_corners=False)
    feats_raw = model.net.block_fusion(x3 + up4 + up5)
    reliability = model.net.heatmap_head(feats_raw)
    kp_logits = model.net.keypoint_head(model.net._unfold2d(norm_x, ws=8))
    return {
        "norm_x": norm_x.contiguous(),
        "x1_skip": x1_skip.contiguous(),
        "x2": x2.contiguous(),
        "x3": x3.contiguous(),
        "x4": x4.contiguous(),
        "x5": x5.contiguous(),
        "feats_raw": feats_raw.contiguous(),
        "reliability": reliability.contiguous(),
        "kp_logits": kp_logits.contiguous(),
        "rh_rw": torch.tensor([rh, rw], dtype=torch.float32),
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    pt_path = fetch(XFEAT_PT_URL, DL_DIR / "xfeat.pt", XFEAT_PT_SHA256)
    st_path = fetch(XFEAT_ST_URL, DL_DIR / "xfeat.safetensors", XFEAT_ST_SHA256)
    verify_checkpoints(pt_path, st_path)

    # Fetch pinned VerLab modules
    REF_DIR.mkdir(parents=True, exist_ok=True)
    (REF_DIR / "__init__.py").write_text("", encoding="utf-8")
    (REF_DIR / "modules").mkdir(exist_ok=True)
    (REF_DIR / "modules" / "__init__.py").write_text("", encoding="utf-8")
    for name, url in REF_FILES.items():
        fetch(url, REF_DIR / "modules" / name)

    sys.path.insert(0, str(REF_DIR))
    from modules.xfeat import XFeat  # type: ignore

    model = XFeat(weights=str(pt_path), top_k=4096, detection_threshold=0.05).cpu().eval()
    model.dev = torch.device("cpu")

    fixtures: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        # Case 1: Grayscale pair (128, 160) with translation dx=12, dy=-7
        g_a = make_synthetic_image(128, 160, 1, seed=42)
        g_b = shift_image(g_a, dx=12, dy=-7)
        fixtures["case1_img_a"] = g_a.contiguous()
        fixtures["case1_img_b"] = g_b.contiguous()
        for k, v in capture_stages(model, g_a).items():
            fixtures[f"case1_{k}"] = v

        sp_a = model.detectAndCompute(g_a, top_k=4096)[0]
        sp_b = model.detectAndCompute(g_b, top_k=4096)[0]
        fixtures["case1_sp_kpts_a"] = sp_a["keypoints"].contiguous().float()
        fixtures["case1_sp_scores_a"] = sp_a["scores"].contiguous().float()
        fixtures["case1_sp_descs_a"] = sp_a["descriptors"].contiguous().float()
        fixtures["case1_sp_kpts_b"] = sp_b["keypoints"].contiguous().float()
        fixtures["case1_sp_scores_b"] = sp_b["scores"].contiguous().float()
        fixtures["case1_sp_descs_b"] = sp_b["descriptors"].contiguous().float()

        idx0, idx1 = model.match(sp_a["descriptors"], sp_b["descriptors"], min_cossim=-1.0)
        fixtures["case1_mnn_idx_a"] = idx0.to(torch.int64).contiguous()
        fixtures["case1_mnn_idx_b"] = idx1.to(torch.int64).contiguous()

        star_a, star_b = model.match_xfeat_star(g_a, g_b, top_k=4096)
        fixtures["case1_star_pts_a"] = torch.from_numpy(star_a).float().contiguous()
        fixtures["case1_star_pts_b"] = torch.from_numpy(star_b).float().contiguous()

        # Also capture dense multiscale intermediate + fine refinement for case1
        dense_a = model.detectAndComputeDense(g_a, top_k=4096, multiscale=True)
        dense_b = model.detectAndComputeDense(g_b, top_k=4096, multiscale=True)
        fixtures["case1_dense_kpts_a"] = dense_a["keypoints"][0].contiguous().float()
        fixtures["case1_dense_descs_a"] = dense_a["descriptors"][0].contiguous().float()
        fixtures["case1_dense_scales_a"] = dense_a["scales"][0].contiguous().float()
        c_idx0, c_idx1 = model.match(dense_a["descriptors"][0], dense_b["descriptors"][0], min_cossim=-1.0)
        fixtures["case1_dense_coarse_idx_a"] = c_idx0.to(torch.int64).contiguous()
        fixtures["case1_dense_coarse_idx_b"] = c_idx1.to(torch.int64).contiguous()
        if len(c_idx0) > 0:
            fine_logits = model.net.fine_matcher(
                torch.cat([dense_a["descriptors"][0][c_idx0], dense_b["descriptors"][0][c_idx1]], dim=-1)
            )
            fixtures["case1_fine_logits"] = fine_logits.contiguous().float()

        # Case 2: Odd non-square RGB (137, 195, 3)
        rgb_a = make_synthetic_image(137, 195, 3, seed=123)
        rgb_b = shift_image(rgb_a, dx=-9, dy=11)
        fixtures["case2_img_a"] = rgb_a.contiguous()
        fixtures["case2_img_b"] = rgb_b.contiguous()
        for k, v in capture_stages(model, rgb_a).items():
            fixtures[f"case2_{k}"] = v
        sp2_a = model.detectAndCompute(rgb_a, top_k=4096)[0]
        fixtures["case2_sp_kpts_a"] = sp2_a["keypoints"].contiguous().float()
        fixtures["case2_sp_scores_a"] = sp2_a["scores"].contiguous().float()
        fixtures["case2_sp_descs_a"] = sp2_a["descriptors"].contiguous().float()
        star2_a, star2_b = model.match_xfeat_star(rgb_a, rgb_b, top_k=4096)
        fixtures["case2_star_pts_a"] = torch.from_numpy(star2_a).float().contiguous()
        fixtures["case2_star_pts_b"] = torch.from_numpy(star2_b).float().contiguous()

        # Case 3: Flat constant image (96, 96) -> 0 sparse keypoints
        flat = torch.full((1, 1, 96, 96), 0.5, dtype=torch.float32)
        fixtures["case3_flat"] = flat
        sp3 = model.detectAndCompute(flat, top_k=4096)[0]
        fixtures["case3_sp_kpts"] = sp3["keypoints"].contiguous().float()

    out_path = DL_DIR / "xfeat_golden.safetensors"
    save_file(
        fixtures,
        str(out_path),
        metadata={"torch_version": torch.__version__, "verlab_commit": VERLAB_COMMIT},
    )
    print(f"Saved golden fixtures -> {out_path} ({len(fixtures)} tensors)")
    print(
        f"Summary: case1_sp={fixtures['case1_sp_kpts_a'].shape[0]}, "
        f"case1_mnn={fixtures['case1_mnn_idx_a'].shape[0]}, "
        f"case1_star={fixtures['case1_star_pts_a'].shape[0]}, "
        f"case2_sp={fixtures['case2_sp_kpts_a'].shape[0]}, "
        f"case2_star={fixtures['case2_star_pts_a'].shape[0]}, "
        f"case3_sp={fixtures['case3_sp_kpts'].shape[0]}"
    )


if __name__ == "__main__":
    main()
