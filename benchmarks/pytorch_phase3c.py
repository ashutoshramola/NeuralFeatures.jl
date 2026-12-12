import hashlib
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
ROMA_REF = ROOT / "tools" / "oracle" / "roma_ref"
ROMA_PTH = ROOT / "test" / "fixtures" / "downloads" / "roma_outdoor.pth"
DINO_PTH = ROOT / "test" / "fixtures" / "downloads" / "dinov2_vitl14_pretrain.pth"
ROMA_PTH_SHA256 = "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba"
DINO_PTH_SHA256 = "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"


def _verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")

sys.path.insert(0, str(ROMA_REF))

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

from romatch.models.model_zoo.roma_models import roma_model  # type: ignore

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def make_pair(h: int = 480, w: int = 640):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (
        0.35 * np.sin(xx * 0.13 + yy * 0.08)
        + 0.25 * np.cos(xx * 0.27 - yy * 0.19)
        + 0.20 * np.sin((xx - w * 0.4) ** 2 * 0.002 + (yy - h * 0.5) ** 2 * 0.002)
    )
    img0 = np.clip(0.5 + 0.35 * base, 0.0, 1.0).astype(np.float32)
    chans = [
        img0,
        np.clip(np.roll(img0, 1, axis=1) * 0.9 + 0.05, 0.0, 1.0).astype(np.float32),
        np.clip(np.roll(img0, -1, axis=0) * 0.85 + 0.08, 0.0, 1.0).astype(np.float32),
    ]
    im_a = torch.from_numpy(np.stack(chans, axis=0)[None, :, :, :])
    im_b = torch.roll(im_a, shifts=(4, -6), dims=(2, 3)).contiguous()
    return im_a, im_b


def preprocess(img: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    x = F.interpolate(img, size=size, mode="bicubic", align_corners=False)
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def main() -> None:
    if not (ROMA_PTH.exists() and DINO_PTH.exists()):
        raise FileNotFoundError("Missing Phase 3C checkpoints; run tools/oracle/generate_phase3c_fixtures.py first")

    _verify_sha256(ROMA_PTH, ROMA_PTH_SHA256)
    _verify_sha256(DINO_PTH, DINO_PTH_SHA256)
    torch.set_float32_matmul_precision("highest")
    roma_sd = torch.load(ROMA_PTH, map_location="cpu", weights_only=True)
    dino_sd = torch.load(DINO_PTH, map_location="cpu", weights_only=True)

    im_a, im_b = make_pair(480, 640)
    print(f"PyTorch {torch.__version__} | CPU threads={torch.get_num_threads()} @ 640x480")

    for upsample in (False, True):
        tag = "560->864" if upsample else "560     "
        model = roma_model(
            resolution=(560, 560),
            upsample_preds=upsample,
            weights=roma_sd,
            dinov2_weights=dino_sd,
            device=torch.device("cpu"),
            amp_dtype=torch.float32,
            symmetric=False,
            use_custom_corr=False,
            upsample_res=(864, 864),
        )
        model.eval()
        model.encoder.dinov2_vitl14[0] = model.encoder.dinov2_vitl14[0].float().eval()

        def run_once():
            with torch.inference_mode():
                ac = preprocess(im_a, (560, 560))
                bc = preprocess(im_b, (560, 560))
                if upsample:
                    au = preprocess(im_a, (864, 864))
                    bu = preprocess(im_b, (864, 864))
                    return model.match(ac, bc, im_A_high_res=au, im_B_high_res=bu, batched=True)
                return model.match(ac, bc, batched=True)

        warp, conf = run_once()
        times_ms = []
        for _ in range(2):
            t0 = time.perf_counter()
            warp, conf = run_once()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        print(f"  RoMa CPU  FP32 {tag}  p50={p50:.2f}ms p95={p95:.2f}ms mean_conf={float(conf.mean()):.4f}")


if __name__ == "__main__":
    main()
