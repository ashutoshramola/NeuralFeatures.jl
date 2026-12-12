import hashlib
import statistics
import sys
import time
import types
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REF_DIR = ROOT / "tools" / "oracle" / "lightglue_ref"
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
CHECKPOINT_SHA256 = {
    "superpoint_v1.pth": "52b6708629640ca883673b5d5c097c4ddad37d8048b33f09c8ca0d69db12c40e",
    "aliked-n16.pth": "5be8704840ed662d9d8c561bf7279c222092674e7eb05fd0feab94899e9d82f2",
    "superpoint_lightglue.pth": "6ff7040d0a497fc6639337946d7538dae07428c18f77a067a0b5a960e7cc551a",
    "aliked_lightglue.pth": "d975e965b105311a6143194852297dff4f02aea5cc2e10cecfed966ca0e22503",
}


def _load_verified_checkpoint(path: Path):
    expected = CHECKPOINT_SHA256[path.name]
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}")
    return torch.load(path, map_location="cpu", weights_only=True)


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
            return image if image.shape[-3] == 3 else image.repeat(1, 3, 1, 1)

        color_mod.rgb_to_grayscale = rgb_to_grayscale
        color_mod.grayscale_to_rgb = grayscale_to_rgb
        kornia_mod.color = color_mod
        sys.modules["kornia"] = kornia_mod
        sys.modules["kornia.color"] = color_mod


def load_models():
    install_shims()
    sys.path.insert(0, str(REF_DIR))
    from lightglue.aliked import ALIKED, DKD, SDDH, ConvBlock  # type: ignore
    from lightglue.lightglue import LightGlue  # type: ignore
    from lightglue.superpoint import SuperPoint  # type: ignore
    from torchvision.models import resnet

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
    sp.load_state_dict(_load_verified_checkpoint(DL_DIR / "superpoint_v1.pth"))
    sp.eval()

    al = ALIKED.__new__(ALIKED)
    torch.nn.Module.__init__(al)
    al.conf = types.SimpleNamespace(
        origin="center",
        model_name="aliked-n16",
        max_num_keypoints=4096,
        detection_threshold=0.2,
        nms_radius=2,
    )
    a1, a2, a3, a4, dim, K, M = ALIKED.cfgs["aliked-n16"]
    al.pool2 = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    al.pool4 = torch.nn.AvgPool2d(kernel_size=4, stride=4)
    al.norm = torch.nn.BatchNorm2d
    al.gate = torch.nn.SELU(inplace=True)
    al.block1 = ConvBlock(3, a1, al.gate, al.norm, conv_type="conv")
    al.block2 = al.get_resblock(a1, a2, "conv", False)
    al.block3 = al.get_resblock(a2, a3, "dcn", False)
    al.block4 = al.get_resblock(a3, a4, "dcn", False)
    al.conv1 = resnet.conv1x1(a1, dim // 4)
    al.conv2 = resnet.conv1x1(a2, dim // 4)
    al.conv3 = resnet.conv1x1(a3, dim // 4)
    al.conv4 = resnet.conv1x1(dim, dim // 4)
    al.upsample2 = torch.nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
    al.upsample4 = torch.nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True)
    al.upsample8 = torch.nn.Upsample(scale_factor=8, mode="bilinear", align_corners=True)
    al.upsample32 = torch.nn.Upsample(scale_factor=32, mode="bilinear", align_corners=True)
    al.score_head = torch.nn.Sequential(
        resnet.conv1x1(dim, 8), al.gate, resnet.conv3x3(8, 4), al.gate, resnet.conv3x3(4, 4), al.gate, resnet.conv3x3(4, 1)
    )
    al.desc_head = SDDH(dim, K, M, gate=al.gate, conv2D=False, mask=False)
    al.dkd = DKD(radius=2, top_k=-1, scores_th=0.2, n_limit=4096)
    al.load_state_dict(_load_verified_checkpoint(DL_DIR / "aliked-n16.pth"))
    al.eval()

    def build_lg(feat: str, p: Path):
        lg = LightGlue(
            features=None,
            input_dim=256 if feat == "superpoint" else 128,
            descriptor_dim=256,
            n_layers=9,
            num_heads=4,
            flash=False,
            depth_confidence=0.95,
            width_confidence=0.99,
            filter_threshold=0.1,
        )
        sd = _load_verified_checkpoint(p)
        for i in range(lg.conf.n_layers):
            sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn"): v for k, v in sd.items()}
            sd = {k.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
        lg.load_state_dict(sd, strict=False)
        return lg.eval()

    lg_sp = build_lg("superpoint", DL_DIR / "superpoint_lightglue.pth")
    lg_al = build_lg("aliked", DL_DIR / "aliked_lightglue.pth")
    return sp, al, lg_sp, lg_al


def bench_fn(fn, warmup=2, iters=10):
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t0) * 1e3)
    ts = sorted(times)
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))], out


def main():
    sp, al, lg_sp, lg_al = load_models()
    torch.manual_seed(42)
    w, h = 640, 480
    xa = torch.rand(1, 3, h, w, dtype=torch.float32)
    xb = torch.roll(xa, shifts=4, dims=3)
    sz = torch.tensor([[float(w), float(h)]], dtype=torch.float32)

    print(f"PyTorch {torch.__version__} CPU threads={torch.get_num_threads()} @ {w}x{h}")
    with torch.inference_mode():
        sp_p50, sp_p95, fa_sp = bench_fn(lambda: sp({"image": xa}), warmup=2, iters=8)
        al_p50, al_p95, fa_al = bench_fn(lambda: al({"image": xa}), warmup=2, iters=8)

        def pipe_sp():
            f0 = sp({"image": xa})
            f1 = sp({"image": xb})
            return lg_sp(
                {
                    "image0": {"keypoints": f0["keypoints"], "descriptors": f0["descriptors"], "image_size": sz},
                    "image1": {"keypoints": f1["keypoints"], "descriptors": f1["descriptors"], "image_size": sz},
                }
            )

        def pipe_al():
            f0 = al({"image": xa})
            f1 = al({"image": xb})
            return lg_al(
                {
                    "image0": {"keypoints": f0["keypoints"], "descriptors": f0["descriptors"], "image_size": sz},
                    "image1": {"keypoints": f1["keypoints"], "descriptors": f1["descriptors"], "image_size": sz},
                }
            )

        psp_p50, psp_p95, out_sp = bench_fn(pipe_sp, warmup=1, iters=5)
        pal_p50, pal_p95, out_al = bench_fn(pipe_al, warmup=1, iters=5)

    print(f"  SuperPoint extract  : p50={sp_p50:.2f}ms p95={sp_p95:.2f}ms kpts={fa_sp['keypoints'].shape[1]}")
    print(f"  ALIKED-N16 extract  : p50={al_p50:.2f}ms p95={al_p95:.2f}ms kpts={fa_al['keypoints'].shape[1]}")
    print(f"  SP+LightGlue match  : p50={psp_p50:.2f}ms p95={psp_p95:.2f}ms matches={out_sp['matches'][0].shape[0]} stop={out_sp['stop']}")
    print(f"  AL+LightGlue match  : p50={pal_p50:.2f}ms p95={pal_p95:.2f}ms matches={out_al['matches'][0].shape[0]} stop={out_al['stop']}")


if __name__ == "__main__":
    main()
