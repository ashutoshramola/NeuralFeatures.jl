import copy
import statistics
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
ORACLE = ROOT / "tools" / "oracle"
CHECKPOINT = ROOT / "test" / "fixtures" / "downloads" / "loftr_outdoor.safetensors"


class MixedBackbone(torch.nn.Module):
    """Run the FPN in mixed precision and hand FP32 maps to the matcher."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, image):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            coarse, fine = self.backbone(image)
        return coarse.float(), fine.float()


def load_model(checkpoint):
    sys.path.insert(0, str(ORACLE))
    from generate_phase3a_fixtures import install_shims

    install_shims()
    sys.path.insert(0, str(ORACLE / "loftr_ref"))
    from src.loftr import LoFTR, default_cfg

    model = LoFTR(config=copy.deepcopy(default_cfg))
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.eval()


def make_images(width, height):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    values = (743 * x + 457 * y + (17 * x * y) % 5087 + (x // 17) * (y // 13)) % 251
    a = (values.to(torch.float32) / 250).reshape(1, 1, height, width)
    return a, torch.roll(a, shifts=4, dims=-1)


@torch.inference_mode()
def benchmark(model, a, b, *, warmup=3, iterations=10):
    on_cuda = a.is_cuda

    def match_pair():
        data = {"image0": a, "image1": b}
        model(data)
        return data["mconf"].numel()

    for _ in range(warmup):
        match_pair()
    if on_cuda:
        torch.cuda.synchronize(a.device)
        torch.cuda.reset_peak_memory_stats(a.device)

    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        matches = match_pair()
        if on_cuda:
            torch.cuda.synchronize(a.device)
        times.append((time.perf_counter() - start) * 1e3)

    p50 = statistics.median(times)
    p95 = torch.quantile(torch.tensor(times, dtype=torch.float64), 0.95).item()
    peak = torch.cuda.max_memory_allocated(a.device) if on_cuda else None
    return p50, p95, matches, peak


def report(label, result):
    p50, p95, matches, peak = result
    memory = f" peak_allocated={peak / 2**20:.1f}MiB" if peak is not None else ""
    print(f"  {label:22} p50={p50:.2f}ms p95={p95:.2f}ms matches={matches}{memory}")


def main():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    width, height = 640, 480
    a, b = make_images(width, height)
    model = load_model(CHECKPOINT)
    print(f"PyTorch {torch.__version__} | CPU threads={torch.get_num_threads()} @ {width}x{height}")
    report("LoFTR CPU FP32", benchmark(model, a, b))
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        print(f"  GPU={torch.cuda.get_device_name(device)}")
        a, b = a.to(device), b.to(device)
        model.to(device)
        report("LoFTR CUDA FP32", benchmark(model, a, b))
        model.backbone = MixedBackbone(model.backbone).eval()
        report("LoFTR CUDA MP", benchmark(model, a, b))
    else:
        print("  CUDA unavailable")


if __name__ == "__main__":
    main()
