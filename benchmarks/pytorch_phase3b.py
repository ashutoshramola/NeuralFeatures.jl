import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
ROMA_REF = ROOT / "tools" / "oracle" / "roma_ref"
VERLAB_REF = ROOT / "tools" / "oracle" / "verlab_ref"
CKPT_PTH = ROOT / "test" / "fixtures" / "downloads" / "tiny_roma_v1_outdoor.pth"
TINY_PTH_SHA256 = "3e2ac3481f754243eb3f5c8ea0358667561f1ce139c3edd03d7d21927ffba30c"


def _verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")

sys.path.insert(0, str(ROMA_REF))
sys.path.insert(0, str(VERLAB_REF))

import importlib.util
import types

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

from modules.model import XFeatModel  # type: ignore

tiny_spec = importlib.util.spec_from_file_location(
    "roma_tiny_ref", ROMA_REF / "romatch" / "models" / "tiny.py"
)
tiny_mod = importlib.util.module_from_spec(tiny_spec)
assert tiny_spec is not None and tiny_spec.loader is not None
tiny_spec.loader.exec_module(tiny_mod)
TinyRoMa = tiny_mod.TinyRoMa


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


def main() -> None:
    if not CKPT_PTH.exists():
        raise FileNotFoundError(f"Missing {CKPT_PTH}; run tools/oracle/generate_phase3b_fixtures.py first")

    _verify_sha256(CKPT_PTH, TINY_PTH_SHA256)
    model = TinyRoMa(xfeat=XFeatModel(), freeze_xfeat=False, exact_softmax=False)
    model.load_state_dict(torch.load(CKPT_PTH, map_location="cpu", weights_only=True), strict=True)
    model.eval()

    im_a, im_b = make_pair(480, 640)

    def run_once():
        with torch.inference_mode():
            warp, conf = model.match(im_a, im_b, batched=False)
        return warp, conf

    # Warmup
    warp, conf = run_once()
    times_ms = []
    for _ in range(10):
        t0 = time.perf_counter()
        warp, conf = run_once()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(times_ms, 50))
    p95 = float(np.percentile(times_ms, 95))
    mean_c = float(conf.mean())
    print(f"PyTorch {torch.__version__} | CPU threads={torch.get_num_threads()} @ 640x480")
    print(f"  TinyRoMa CPU FP32       p50={p50:.2f}ms p95={p95:.2f}ms mean_conf={mean_c:.4f}")
    if torch.cuda.is_available():
        print("  CUDA available")
    else:
        print("  CUDA unavailable")


if __name__ == "__main__":
    main()
