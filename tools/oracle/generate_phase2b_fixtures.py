import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from _safetensors_io import load_verified_torch_checkpoint, save_deterministic_safetensors, sha256_file

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
REF_DIR = ROOT / "tools" / "oracle" / "lightglue_ref"

LIGHTGLUE_COMMIT = "5a650c444718caffc2669dc0094cde908f42dd73"
ALIKED_PY_URL = f"https://raw.githubusercontent.com/cvg/LightGlue/{LIGHTGLUE_COMMIT}/lightglue/aliked.py"
ALIKED_PTH_URL = "https://github.com/Shiaoming/ALIKED/raw/main/models/aliked-n16.pth"
ALIKED_PTH_SHA256 = "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2"
LG_ALIKED_PTH_SHA256 = "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503"


def fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"Downloading {url} -> {dest}")
        urllib.request.urlretrieve(url, dest)
    return dest


def install_shims() -> None:
    if "cv2" not in sys.modules:
        sys.modules["cv2"] = types.ModuleType("cv2")
    if "kornia" not in sys.modules:
        kornia_mod = types.ModuleType("kornia")
        color_mod = types.ModuleType("kornia.color")

        def rgb_to_grayscale(image: torch.Tensor) -> torch.Tensor:
            r, g, b = image[:, 0:1], image[:, 1:2], image[:, 2:3]
            return 0.299 * r + 0.587 * g + 0.114 * b

        def grayscale_to_rgb(image: torch.Tensor) -> torch.Tensor:
            if image.shape[-3] == 3:
                return image
            return image.repeat(1, 3, 1, 1)

        color_mod.rgb_to_grayscale = rgb_to_grayscale
        color_mod.grayscale_to_rgb = grayscale_to_rgb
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
    digest = save_deterministic_safetensors(clean, out_path, metadata={"model": name, "lightglue_commit": LIGHTGLUE_COMMIT})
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


def build_aliked_n16(sd_path: Path):
    from lightglue.aliked import ALIKED, DKD, SDDH, ConvBlock  # type: ignore

    al = ALIKED.__new__(ALIKED)
    torch.nn.Module.__init__(al)
    al.conf = types.SimpleNamespace(
        origin="center",
        model_name="aliked-n16",
        max_num_keypoints=4096,
        detection_threshold=0.2,
        nms_radius=2,
    )
    c1, c2, c3, c4, dim, K, M = ALIKED.cfgs["aliked-n16"]
    conv_types = ["conv", "conv", "dcn", "dcn"]
    al.pool2 = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    al.pool4 = torch.nn.AvgPool2d(kernel_size=4, stride=4)
    al.norm = torch.nn.BatchNorm2d
    al.gate = torch.nn.SELU(inplace=True)
    al.block1 = ConvBlock(3, c1, al.gate, al.norm, conv_type=conv_types[0])
    al.block2 = al.get_resblock(c1, c2, conv_types[1], False)
    al.block3 = al.get_resblock(c2, c3, conv_types[2], False)
    al.block4 = al.get_resblock(c3, c4, conv_types[3], False)

    from torchvision.models import resnet

    al.conv1 = resnet.conv1x1(c1, dim // 4)
    al.conv2 = resnet.conv1x1(c2, dim // 4)
    al.conv3 = resnet.conv1x1(c3, dim // 4)
    al.conv4 = resnet.conv1x1(dim, dim // 4)
    al.upsample2 = torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
    al.upsample4 = torch.nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True)
    al.upsample8 = torch.nn.Upsample(scale_factor=8, mode="bilinear", align_corners=True)
    al.upsample32 = torch.nn.Upsample(scale_factor=32, mode="bilinear", align_corners=True)
    al.score_head = torch.nn.Sequential(
        resnet.conv1x1(dim, 8),
        al.gate,
        resnet.conv3x3(8, 4),
        al.gate,
        resnet.conv3x3(4, 4),
        al.gate,
        resnet.conv3x3(4, 1),
    )
    al.desc_head = SDDH(dim, K, M, gate=al.gate, conv2D=False, mask=False)
    al.dkd = DKD(radius=2, top_k=-1, scores_th=0.2, n_limit=4096)

    sd = load_verified_torch_checkpoint(sd_path, ALIKED_PTH_SHA256)
    al.load_state_dict(sd, strict=True)
    return al.eval()


def build_lg_aliked(sd_path: Path):
    from lightglue.lightglue import LightGlue  # type: ignore

    lg = LightGlue(
        features=None,
        input_dim=128,
        descriptor_dim=256,
        n_layers=9,
        num_heads=4,
        flash=False,
        depth_confidence=0.95,
        width_confidence=0.99,
        filter_threshold=0.1,
    )
    sd = load_verified_torch_checkpoint(sd_path, LG_ALIKED_PTH_SHA256)
    for i in range(lg.conf.n_layers):
        sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn"): v for k, v in sd.items()}
        sd = {k.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
    lg.load_state_dict(sd, strict=False)
    return lg.eval()


def run_aliked_stages(al, img: torch.Tensor):
    x = img.repeat(1, 3, 1, 1) if img.shape[1] == 1 else img
    feature_map, score_map = al.extract_dense_map(x)
    keypoints, kptscores, _ = al.dkd(score_map)
    descriptors, offsets = al.desc_head(feature_map, keypoints)
    out = al({"image": img})
    return feature_map, score_map, offsets[0], out


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)

    fetch(ALIKED_PY_URL, REF_DIR / "lightglue" / "aliked.py")
    al_pth = fetch(ALIKED_PTH_URL, DL_DIR / "aliked-n16.pth")
    lg_al_pth = DL_DIR / "aliked_lightglue.pth"
    assert lg_al_pth.exists(), f"Missing {lg_al_pth}; run generate_phase2a_fixtures.py first"

    print(f"Source aliked-n16.pth sha256 = {sha256_file(al_pth)}")

    install_shims()
    sys.path.insert(0, str(REF_DIR))
    al = build_aliked_n16(al_pth)
    lg = build_lg_aliked(lg_al_pth)

    export_clean_safetensors("aliked_n16", al.state_dict(), DL_DIR / "aliked_n16.safetensors")

    fixtures: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        # Case 1: Grayscale 128x160 pair
        g_a = make_synthetic_image(128, 160, 1, seed=42)
        g_b = shift_image(g_a, dx=12, dy=-7)
        fixtures["al_case1_img_a"] = g_a.contiguous()
        fixtures["al_case1_img_b"] = g_b.contiguous()
        fm_a, sm_a, off_a, out_a = run_aliked_stages(al, g_a)
        _, _, _, out_b = run_aliked_stages(al, g_b)

        fixtures["al_case1_feature_map_a"] = fm_a.contiguous().float()
        fixtures["al_case1_score_map_a"] = sm_a.contiguous().float()
        fixtures["al_case1_sddh_offsets_a"] = off_a.contiguous().float()
        fixtures["al_case1_kpts_a"] = out_a["keypoints"][0].contiguous().float()
        fixtures["al_case1_scores_a"] = out_a["keypoint_scores"][0].contiguous().float()
        fixtures["al_case1_descs_a"] = out_a["descriptors"][0].contiguous().float()
        fixtures["al_case1_kpts_b"] = out_b["keypoints"][0].contiguous().float()
        fixtures["al_case1_scores_b"] = out_b["keypoint_scores"][0].contiguous().float()
        fixtures["al_case1_descs_b"] = out_b["descriptors"][0].contiguous().float()

        sz1 = torch.tensor([[160.0, 128.0]], dtype=torch.float32)
        lg1 = lg(
            {
                "image0": {"keypoints": out_a["keypoints"], "descriptors": out_a["descriptors"], "image_size": sz1},
                "image1": {"keypoints": out_b["keypoints"], "descriptors": out_b["descriptors"], "image_size": sz1},
            }
        )
        fixtures["al_case1_lg_stop_layer"] = torch.tensor([lg1["stop"]], dtype=torch.int64)
        fixtures["al_case1_lg_idx_a"] = lg1["matches"][0][:, 0].to(torch.int64).contiguous()
        fixtures["al_case1_lg_idx_b"] = lg1["matches"][0][:, 1].to(torch.int64).contiguous()
        fixtures["al_case1_lg_scores"] = lg1["scores"][0].contiguous().float()

        # Case 2: Odd non-square RGB 137x195x3 pair (InputPadder div_by=32)
        rgb_a = make_synthetic_image(137, 195, 3, seed=123)
        rgb_b = shift_image(rgb_a, dx=-9, dy=11)
        fixtures["al_case2_img_a"] = rgb_a.contiguous()
        fixtures["al_case2_img_b"] = rgb_b.contiguous()
        fm2_a, sm2_a, _, out2_a = run_aliked_stages(al, rgb_a)
        _, _, _, out2_b = run_aliked_stages(al, rgb_b)

        fixtures["al_case2_feature_map_a"] = fm2_a.contiguous().float()
        fixtures["al_case2_score_map_a"] = sm2_a.contiguous().float()
        fixtures["al_case2_kpts_a"] = out2_a["keypoints"][0].contiguous().float()
        fixtures["al_case2_scores_a"] = out2_a["keypoint_scores"][0].contiguous().float()
        fixtures["al_case2_descs_a"] = out2_a["descriptors"][0].contiguous().float()

        sz2 = torch.tensor([[195.0, 137.0]], dtype=torch.float32)
        lg2 = lg(
            {
                "image0": {"keypoints": out2_a["keypoints"], "descriptors": out2_a["descriptors"], "image_size": sz2},
                "image1": {"keypoints": out2_b["keypoints"], "descriptors": out2_b["descriptors"], "image_size": sz2},
            }
        )
        fixtures["al_case2_lg_stop_layer"] = torch.tensor([lg2["stop"]], dtype=torch.int64)
        fixtures["al_case2_lg_idx_a"] = lg2["matches"][0][:, 0].to(torch.int64).contiguous()
        fixtures["al_case2_lg_idx_b"] = lg2["matches"][0][:, 1].to(torch.int64).contiguous()
        fixtures["al_case2_lg_scores"] = lg2["scores"][0].contiguous().float()

        # Case 3: Flat constant 96x96 image (DKD threshold fallback)
        flat = torch.full((1, 1, 96, 96), 0.5, dtype=torch.float32)
        fixtures["al_case3_flat"] = flat
        _, _, _, out3 = run_aliked_stages(al, flat)
        fixtures["al_case3_kpts"] = out3["keypoints"][0].contiguous().float()
        fixtures["al_case3_scores"] = out3["keypoint_scores"][0].contiguous().float()

    golden_path = DL_DIR / "phase2b_golden.safetensors"
    save_deterministic_safetensors(fixtures, golden_path, metadata={"torch_version": torch.__version__, "lightglue_commit": LIGHTGLUE_COMMIT})
    print(f"Saved golden fixtures -> {golden_path} ({len(fixtures)} tensors)")
    print(
        f"Summary: al_case1={fixtures['al_case1_kpts_a'].shape[0]}, "
        f"al_case1_lg={fixtures['al_case1_lg_idx_a'].shape[0]} (stop={fixtures['al_case1_lg_stop_layer'].item()}), "
        f"al_case2={fixtures['al_case2_kpts_a'].shape[0]}, "
        f"al_case2_lg={fixtures['al_case2_lg_idx_a'].shape[0]} (stop={fixtures['al_case2_lg_stop_layer'].item()}), "
        f"al_case3={fixtures['al_case3_kpts'].shape[0]}"
    )


if __name__ == "__main__":
    main()
