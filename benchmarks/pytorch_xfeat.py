import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "oracle" / "verlab_ref"))
from modules.xfeat import XFeat  # type: ignore


def main():
    ckpt = ROOT / "test" / "fixtures" / "downloads" / "xfeat.pt"
    m = XFeat(weights=str(ckpt)).cpu().eval()
    m.dev = torch.device("cpu")
    torch.manual_seed(42)
    print(f"PyTorch {torch.__version__} CPU threads={torch.get_num_threads()}")
    for w, h in ((640, 480), (1280, 960)):
        x = torch.rand(1, 3, h, w, dtype=torch.float32)
        with torch.inference_mode():
            for _ in range(3):
                m.detectAndCompute(x, top_k=4096)
            times = []
            for _ in range(15):
                t0 = time.perf_counter()
                out = m.detectAndCompute(x, top_k=4096)
                times.append((time.perf_counter() - t0) * 1e3)
        times_s = sorted(times)
        p50 = statistics.median(times_s)
        p95 = times_s[int(0.95 * (len(times_s) - 1))]
        kpts = out[0]["keypoints"].shape[0]
        print(f"  [{w}x{h}] p50={p50:.2f}ms p95={p95:.2f}ms kpts={kpts}")


if __name__ == "__main__":
    main()
