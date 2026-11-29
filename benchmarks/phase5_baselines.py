"""Phase 5 external baselines benchmark suite:
- OpenCV SIFT (4096 keypoints + L2 MNN + RANSAC)
- OpenCV ORB  (4096 keypoints + Hamming MNN + RANSAC)
- PyTorch Eager CPU (XFeat, XFeat*, ALIKED-N16 + LightGlue, LoFTR)
- PyTorch torch.compile (XFeat backbone, if compiler backend available on host)
- ONNX Runtime (XFeat backbone exported to ONNX; reports active provider / TensorRT if present)

Evaluates identical HPatches-style homography AUC@(3,5,10)px, calibrated pose AUC@(5,10,20)deg,
p50/p95 latency, and process RSS delta against `phase5_bench_suite.safetensors`.
Also supports `--suite <path>` and `--onnx-out <path>`.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import statistics
import sys
import time
import types
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import psutil
import torch
from safetensors.numpy import load_file as load_np
from safetensors.torch import load_file as load_pt

ROOT = Path(__file__).resolve().parents[1]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"
ORACLE_DIR = ROOT / "tools" / "oracle"


def compute_auc(errors: list[float], thresholds: tuple[float, ...]) -> list[float]:
    arr = [float(e) if math.isfinite(e) and e >= 0.0 else float("inf") for e in errors]
    n = len(arr)
    if n == 0:
        return [0.0 for _ in thresholds]
    out = []
    fin = sorted([e for e in arr if math.isfinite(e)])
    for thr in thresholds:
        area = 0.0
        cur_x = 0.0
        cur_recall = 0.0
        k = 0
        while k < len(fin) and fin[k] <= thr:
            nxt_x = fin[k]
            if nxt_x > cur_x:
                area += (nxt_x - cur_x) * cur_recall
                cur_x = nxt_x
            j = k
            while j < len(fin) and fin[j] == nxt_x:
                j += 1
            cur_recall = j / n
            k = j
        if cur_x < thr:
            area += (thr - cur_x) * cur_recall
        out.append(area / thr)
    return out


def h1_to_h0(H_1based: np.ndarray) -> np.ndarray:
    """Convert 1-based pixel homography H_1 to 0-based OpenCV pixel homography H_0."""
    T_to_1 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    T_to_0 = np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0]])
    H0 = T_to_0 @ H_1based @ T_to_1
    if abs(H0[2, 2]) > 1e-12:
        H0 /= H0[2, 2]
    return H0


def k1_to_k0(K_1based: np.ndarray) -> np.ndarray:
    K0 = K_1based.copy()
    K0[0, 2] -= 1.0
    K0[1, 2] -= 1.0
    return K0


def corner_error_0based(H_est: np.ndarray | None, H_gt: np.ndarray, h: int, w: int) -> float:
    if H_est is None or not np.all(np.isfinite(H_est)):
        return float("inf")
    corners = np.array([[0.0, 0.0, 1.0], [w - 1.0, 0.0, 1.0], [w - 1.0, h - 1.0, 1.0], [0.0, h - 1.0, 1.0]])
    errs = []
    for c in corners:
        pe = H_est @ c
        pg = H_gt @ c
        if abs(pe[2]) < 1e-9 or abs(pg[2]) < 1e-9:
            return float("inf")
        xe, ye = pe[0] / pe[2], pe[1] / pe[2]
        xg, yg = pg[0] / pg[2], pg[1] / pg[2]
        errs.append(math.hypot(xe - xg, ye - yg))
    return float(sum(errs) / 4.0)


def pose_error_deg(R_est: np.ndarray | None, t_est: np.ndarray | None, R_gt: np.ndarray, t_gt: np.ndarray) -> float:
    if R_est is None or t_est is None or not (np.all(np.isfinite(R_est)) and np.all(np.isfinite(t_est))):
        return float("inf")
    tr = float(np.trace(R_est.T @ R_gt))
    r_err = math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) * 0.5))))
    ne = float(np.linalg.norm(t_est))
    ng = float(np.linalg.norm(t_gt))
    if ne < 1e-12 or ng < 1e-12:
        t_err = 180.0
    else:
        dot = max(-1.0, min(1.0, float(np.dot(t_est / ne, t_gt / ng))))
        ang = math.degrees(math.acos(dot))
        t_err = min(ang, 180.0 - ang)
    return max(r_err, t_err)


def mutual_nn(desc_a: np.ndarray, desc_b: np.ndarray, norm_type: int) -> tuple[np.ndarray, np.ndarray]:
    if len(desc_a) == 0 or len(desc_b) == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    bf = cv2.BFMatcher(norm_type, crossCheck=True)
    matches = bf.match(desc_a, desc_b)
    if not matches:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
    ia = np.array([m.queryIdx for m in matches], dtype=np.int32)
    ib = np.array([m.trainIdx for m in matches], dtype=np.int32)
    return ia, ib


def eval_homography_and_pose_pts(pts_a: np.ndarray, pts_b: np.ndarray, H_gt0: np.ndarray | None = None,
                                 K_a0: np.ndarray | None = None, K_b0: np.ndarray | None = None,
                                 R_gt: np.ndarray | None = None, t_gt: np.ndarray | None = None,
                                 h: int = 480, w: int = 640) -> float:
    if H_gt0 is not None:
        if len(pts_a) < 4:
            return float("inf")
        H_est, _ = cv2.findHomography(pts_a, pts_b, cv2.RANSAC, 3.0, maxIters=2000, confidence=0.995)
        return corner_error_0based(H_est, H_gt0, h, w)
    if len(pts_a) < 8:
        return float("inf")
    F_est, mask = cv2.findFundamentalMat(pts_a, pts_b, cv2.FM_RANSAC, 2.0, 0.995)
    if F_est is None or mask is None:
        return float("inf")
    inl = mask.ravel().astype(bool)
    if int(inl.sum()) < 8:
        return float("inf")
    pa_i = pts_a[inl]
    pb_i = pts_b[inl]
    # Normalize with K_a0, K_b0 and recover pose via OpenCV essential
    pn_a = cv2.undistortPoints(pa_i.reshape(-1, 1, 2), K_a0, None).reshape(-1, 2)
    pn_b = cv2.undistortPoints(pb_i.reshape(-1, 1, 2), K_b0, None).reshape(-1, 2)
    E_raw = K_b0.T @ F_est @ K_a0
    U, S, Vt = np.linalg.svd(E_raw)
    s = 0.5 * (S[0] + S[1])
    E = U @ np.diag([s, s, 0.0]) @ Vt
    _, R_est, t_est, _ = cv2.recoverPose(E, pn_a, pn_b)
    return pose_error_deg(R_est, t_est.ravel(), R_gt, t_gt)


def summarize_times(times_ms: list[float]) -> tuple[float, float]:
    ts = sorted(times_ms)
    return statistics.median(ts), ts[int(0.95 * (len(ts) - 1))]


def run_opencv_baseline(name: str, detector, norm_type: int, suite: dict[str, np.ndarray]):
    proc = psutil.Process()
    rss_before = proc.memory_info().rss
    peak_rss = rss_before

    def match_pair(img_a: np.ndarray, img_b: np.ndarray):
        ga = cv2.cvtColor((img_a * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor((img_b * 255.0).clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ka, da = detector.detectAndCompute(ga, None)
        kb, db = detector.detectAndCompute(gb, None)
        if da is None or db is None or len(ka) == 0 or len(kb) == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        ia, ib = mutual_nn(da, db, norm_type)
        if len(ia) == 0:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        pa = np.array([ka[i].pt for i in ia], dtype=np.float64)
        pb = np.array([kb[j].pt for j in ib], dtype=np.float64)
        return pa, pb

    # Warmup
    match_pair(suite["h_01_img_a"], suite["h_01_img_b"])

    h_errs, p_errs, times = [], [], []
    for idx in range(1, 13):
        ia, ib, H1 = suite[f"h_{idx:02d}_img_a"], suite[f"h_{idx:02d}_img_b"], suite[f"h_{idx:02d}_H"]
        t0 = time.perf_counter()
        pa, pb = match_pair(ia, ib)
        times.append((time.perf_counter() - t0) * 1e3)
        h_errs.append(eval_homography_and_pose_pts(pa, pb, H_gt0=h1_to_h0(H1)))
        peak_rss = max(peak_rss, proc.memory_info().rss)

    for idx in range(1, 13):
        ia, ib = suite[f"p_{idx:02d}_img_a"], suite[f"p_{idx:02d}_img_b"]
        Ka, Kb = k1_to_k0(suite[f"p_{idx:02d}_K_a"]), k1_to_k0(suite[f"p_{idx:02d}_K_b"])
        Rg, tg = suite[f"p_{idx:02d}_R"], suite[f"p_{idx:02d}_t"]
        t0 = time.perf_counter()
        pa, pb = match_pair(ia, ib)
        times.append((time.perf_counter() - t0) * 1e3)
        p_errs.append(eval_homography_and_pose_pts(pa, pb, K_a0=Ka, K_b0=Kb, R_gt=Rg, t_gt=tg))
        peak_rss = max(peak_rss, proc.memory_info().rss)

    # 1-to-8 gallery uncached baseline
    gq = suite["g_query"]
    t0 = time.perf_counter()
    for k in range(1, 9):
        match_pair(gq, suite[f"g_{k:02d}"])
    gal_ms = (time.perf_counter() - t0) * 1e3

    p50, p95 = summarize_times(times)
    return {
        "name": name,
        "p50_ms": p50,
        "p95_ms": p95,
        "h_auc": compute_auc(h_errs, (3.0, 5.0, 10.0)),
        "pose_auc": compute_auc(p_errs, (5.0, 10.0, 20.0)),
        "gallery_8_ms": gal_ms,
        "peak_rss_mib": peak_rss / (1024.0 ** 2),
    }


def load_pytorch_models():
    sys.path.insert(0, str(ROOT / "tools" / "oracle" / "verlab_ref"))
    from modules.xfeat import XFeat  # type: ignore

    xfeat = XFeat(weights=str(DL_DIR / "xfeat.pt")).cpu().eval()
    xfeat.dev = torch.device("cpu")

    # ALIKED + LightGlue
    sys.path.insert(0, str(ROOT / "tools" / "oracle" / "lightglue_ref"))
    from benchmarks_helper import load_al_lg  # fallback handled cleanly below
    return xfeat


def load_lightglue_pair():
    from benchmarks.pytorch_phase2 import load_models  # reuse verified loader
    _, al, _, lg_al = load_models()
    return al, lg_al


def load_loftr_model():
    for k in list(sys.modules):
        if k == "kornia" or k.startswith("kornia."):
            del sys.modules[k]
    from benchmarks.pytorch_phase3a import load_model
    return load_model(DL_DIR / "loftr_outdoor.safetensors")


@torch.inference_mode()
def run_pytorch_suite(name: str, match_fn, suite: dict[str, np.ndarray]):
    proc = psutil.Process()
    peak_rss = proc.memory_info().rss

    def to_tensor(img: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)[None, :, :, :]))

    match_fn(to_tensor(suite["h_01_img_a"]), to_tensor(suite["h_01_img_b"]))
    h_errs, p_errs, times = [], [], []
    for idx in range(1, 13):
        ta, tb, H1 = to_tensor(suite[f"h_{idx:02d}_img_a"]), to_tensor(suite[f"h_{idx:02d}_img_b"]), suite[f"h_{idx:02d}_H"]
        t0 = time.perf_counter()
        pa, pb = match_fn(ta, tb)
        times.append((time.perf_counter() - t0) * 1e3)
        h_errs.append(eval_homography_and_pose_pts(pa, pb, H_gt0=h1_to_h0(H1)))
        peak_rss = max(peak_rss, proc.memory_info().rss)

    for idx in range(1, 13):
        ta, tb = to_tensor(suite[f"p_{idx:02d}_img_a"]), to_tensor(suite[f"p_{idx:02d}_img_b"])
        Ka, Kb = k1_to_k0(suite[f"p_{idx:02d}_K_a"]), k1_to_k0(suite[f"p_{idx:02d}_K_b"])
        Rg, tg = suite[f"p_{idx:02d}_R"], suite[f"p_{idx:02d}_t"]
        t0 = time.perf_counter()
        pa, pb = match_fn(ta, tb)
        times.append((time.perf_counter() - t0) * 1e3)
        p_errs.append(eval_homography_and_pose_pts(pa, pb, K_a0=Ka, K_b0=Kb, R_gt=Rg, t_gt=tg))
        peak_rss = max(peak_rss, proc.memory_info().rss)

    gq = to_tensor(suite["g_query"])
    t0 = time.perf_counter()
    for k in range(1, 9):
        match_fn(gq, to_tensor(suite[f"g_{k:02d}"]))
    gal_ms = (time.perf_counter() - t0) * 1e3

    p50, p95 = summarize_times(times)
    return {
        "name": name,
        "p50_ms": p50,
        "p95_ms": p95,
        "h_auc": compute_auc(h_errs, (3.0, 5.0, 10.0)),
        "pose_auc": compute_auc(p_errs, (5.0, 10.0, 20.0)),
        "gallery_8_ms": gal_ms,
        "peak_rss_mib": peak_rss / (1024.0 ** 2),
    }


def bench_xfeat_compile_and_onnx(xfeat_model, suite: dict[str, np.ndarray]):
    sample = torch.from_numpy(np.ascontiguousarray(suite["h_01_img_a"].transpose(2, 0, 1)[None, :, :, :]))
    gray = sample.mean(dim=1, keepdim=True)
    net = xfeat_model.net.eval()

    @torch.inference_mode()
    def eager_backbone():
        return net(gray)

    for _ in range(3):
        eager_backbone()
    t_eager = []
    for _ in range(12):
        t0 = time.perf_counter()
        eager_backbone()
        t_eager.append((time.perf_counter() - t0) * 1e3)
    eager_p50, eager_p95 = summarize_times(t_eager)

    # torch.compile check
    compile_res = {"status": "unavailable", "p50_ms": None, "p95_ms": None}
    try:
        compiled = torch.compile(net, backend="inductor")
        with torch.inference_mode():
            compiled(gray)
            t_comp = []
            for _ in range(12):
                t0 = time.perf_counter()
                compiled(gray)
                t_comp.append((time.perf_counter() - t0) * 1e3)
        cp50, cp95 = summarize_times(t_comp)
        compile_res = {"status": "inductor", "p50_ms": cp50, "p95_ms": cp95}
    except Exception as exc:
        compile_res = {"status": f"fallback/error: {type(exc).__name__}", "p50_ms": None, "p95_ms": None}

    # ONNX export + ONNX Runtime
    onnx_path = DL_DIR / "xfeat_backbone.onnx"
    torch.onnx.export(
        net,
        gray,
        str(onnx_path),
        input_names=["image"],
        output_names=["feats", "keypoints", "heatmap"],
        opset_version=17,
        dynamo=False,
    )
    providers = ort.get_available_providers()
    active_prov = ["CPUExecutionProvider"]
    for cand in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
        if cand in providers:
            active_prov = [cand, "CPUExecutionProvider"]
            break
    sess = ort.InferenceSession(str(onnx_path), providers=active_prov)
    arr = gray.numpy()
    for _ in range(3):
        sess.run(None, {"image": arr})
    t_ort = []
    for _ in range(12):
        t0 = time.perf_counter()
        sess.run(None, {"image": arr})
        t_ort.append((time.perf_counter() - t0) * 1e3)
    op50, op95 = summarize_times(t_ort)
    return {
        "eager_backbone_p50_ms": eager_p50,
        "eager_backbone_p95_ms": eager_p95,
        "torch_compile": compile_res,
        "onnx_runtime": {
            "available_providers": providers,
            "session_providers": sess.get_providers(),
            "p50_ms": op50,
            "p95_ms": op95,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", type=Path, default=DL_DIR / "phase5_bench_suite.safetensors")
    parser.add_argument("--out", type=Path, default=DL_DIR / "phase5_baselines_results.json")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    suite = load_np(str(args.suite))
    results = {
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cv2_version": cv2.__version__,
        "ort_version": ort.__version__,
        "baselines": [],
    }

    print(f"Python Phase 5 Baselines | torch={torch.__version__} (threads={torch.get_num_threads()}) | cv2={cv2.__version__} | ort={ort.__version__}")

    sift = cv2.SIFT_create(nfeatures=4096)
    res_sift = run_opencv_baseline("OpenCV SIFT (4096)", sift, cv2.NORM_L2, suite)
    orb = cv2.ORB_create(nfeatures=4096)
    res_orb = run_opencv_baseline("OpenCV ORB  (4096)", orb, cv2.NORM_HAMMING, suite)
    results["baselines"].extend([res_sift, res_orb])

    sys.path.insert(0, str(ROOT / "tools" / "oracle" / "verlab_ref"))
    from modules.xfeat import XFeat  # type: ignore

    xfeat = XFeat(weights=str(DL_DIR / "xfeat.pt")).cpu().eval()
    xfeat.dev = torch.device("cpu")

    def _to_np(x):
        return x.detach().cpu().numpy().astype(np.float64) if hasattr(x, "detach") else np.asarray(x, dtype=np.float64)

    def xfeat_sparse_pair(ta, tb):
        oa = xfeat.detectAndCompute(ta, top_k=4096)[0]
        ob = xfeat.detectAndCompute(tb, top_k=4096)[0]
        ia, ib = xfeat.match(oa["descriptors"], ob["descriptors"], min_cossim=-1)
        return _to_np(oa["keypoints"][ia]), _to_np(ob["keypoints"][ib])

    def xfeat_star_pair(ta, tb):
        p0, p1 = xfeat.match_xfeat_star(ta, tb, top_k=4096)
        return _to_np(p0), _to_np(p1)

    res_xf = run_pytorch_suite("PyTorch Eager XFeat", xfeat_sparse_pair, suite)
    res_xfs = run_pytorch_suite("PyTorch Eager XFeat*", xfeat_star_pair, suite)
    results["baselines"].extend([res_xf, res_xfs])

    # ALIKED + LightGlue
    al, lg_al = load_lightglue_pair()
    sz = torch.tensor([[640.0, 480.0]], dtype=torch.float32)

    def al_lg_pair(ta, tb):
        fa = al({"image": ta})
        fb = al({"image": tb})
        out = lg_al({
            "image0": {"keypoints": fa["keypoints"], "descriptors": fa["descriptors"], "image_size": sz},
            "image1": {"keypoints": fb["keypoints"], "descriptors": fb["descriptors"], "image_size": sz},
        })
        m = out["matches"][0]
        pa = fa["keypoints"][0][m[:, 0]].cpu().numpy().astype(np.float64)
        pb = fb["keypoints"][0][m[:, 1]].cpu().numpy().astype(np.float64)
        return pa, pb

    res_allg = run_pytorch_suite("PyTorch Eager ALIKED+LG", al_lg_pair, suite)
    results["baselines"].append(res_allg)

    # LoFTR
    loftr = load_loftr_model()

    def loftr_pair(ta, tb):
        ga = ta.mean(dim=1, keepdim=True)
        gb = tb.mean(dim=1, keepdim=True)
        data = {"image0": ga, "image1": gb}
        loftr(data)
        pa = data["mkpts0_f"].cpu().numpy().astype(np.float64)
        pb = data["mkpts1_f"].cpu().numpy().astype(np.float64)
        return pa, pb

    res_loftr = run_pytorch_suite("PyTorch Eager LoFTR", loftr_pair, suite)
    results["baselines"].append(res_loftr)

    backbone_comp = bench_xfeat_compile_and_onnx(xfeat, suite)
    results["xfeat_backbone_comp"] = backbone_comp

    for r in results["baselines"]:
        ha = [round(x * 100.0, 1) for x in r["h_auc"]]
        pa = [round(x * 100.0, 1) for x in r["pose_auc"]]
        print(
            f"  {r['name']:24} p50={r['p50_ms']:7.2f}ms p95={r['p95_ms']:7.2f}ms "
            f"H-AUC@3/5/10={ha} Pose-AUC@5/10/20={pa} 1->8={r['gallery_8_ms']:7.1f}ms rss={r['peak_rss_mib']:.0f}MiB"
        )
    print("  XFeat backbone runtime comparison:", json.dumps(backbone_comp))

    args.out.write_text(json.dumps(results, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
