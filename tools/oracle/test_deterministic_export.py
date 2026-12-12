"""Reproducibility & restricted loading verification for oracle checkpoint conversion."""

from __future__ import annotations

import copy
import shutil
import sys
import tempfile
import types
from pathlib import Path

from _safetensors_io import load_verified_torch_checkpoint
import generate_phase2a_fixtures as p2a
import generate_phase2b_fixtures as p2b
import generate_phase3a_fixtures as p3a
import generate_phase3b_fixtures as p3b

ROOT = Path(__file__).resolve().parents[2]
DL_DIR = ROOT / "test" / "fixtures" / "downloads"

EXPECTED_SAFETENSORS_SHA256 = {
    "superpoint": "10655614d53f43e5f2fb292db9f5af706cd6bad87d2d15eed144743c31ca8e63",
    "lightglue_superpoint": "19fd4cc78b3366314de3a57b187e0884963418632c6f3e4e085fa057d614567f",
    "lightglue_aliked": "80fbcccc76bca95fd8b4e5fd91a8772e95526745dd6b742b2362bacefea6ec1d",
    "aliked_n16": "fbb02706435956e59b97a6292463758f55452655cd635a87a9142f649b7a4cad",
    "loftr_outdoor": "9858df7af6cda49e6c6c09ed844d5a700d28cdf94ea24bdd445415b249cb5a9a",
    "tiny_roma_v1_outdoor": "e973b79e28dcd7da5be2cb04ca684a58ba090878a0f274cba862d4bac378aeac",
}


def main() -> None:
    p2a.install_lightglue_shims()
    sys.path.insert(0, str(p2a.REF_DIR))
    from lightglue.lightglue import LightGlue  # type: ignore
    from lightglue.superpoint import SuperPoint  # type: ignore
    import torch

    sp_pth = DL_DIR / "superpoint_v1.pth"
    assert sp_pth.exists(), f"Missing {sp_pth}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 1. Verify tamper rejection BEFORE torch.load is invoked.
        bad_file = tmp_dir / "tampered.pth"
        shutil.copy2(sp_pth, bad_file)
        with bad_file.open("r+b") as f:
            b0 = f.read(1)
            f.seek(0)
            f.write(bytes([b0[0] ^ 0xFF]))
        try:
            load_verified_torch_checkpoint(bad_file, p2a.WEIGHT_SHA256["superpoint"])
            raise AssertionError("Tampered checkpoint should have been rejected before torch.load")
        except RuntimeError:
            pass

        # 2. Verify all local .pth/.ckpt files load strictly with weights_only=True + verified SHA-256.
        verified_sources = [
            (sp_pth, p2a.WEIGHT_SHA256["superpoint"]),
            (DL_DIR / "superpoint_lightglue.pth", p2a.WEIGHT_SHA256["lightglue_superpoint"]),
            (DL_DIR / "aliked_lightglue.pth", p2a.WEIGHT_SHA256["lightglue_aliked"]),
            (DL_DIR / "aliked-n16.pth", p2b.ALIKED_PTH_SHA256),
            (DL_DIR / "loftr_outdoor.ckpt", p3a.LOFTR_CKPT_SHA256),
            (DL_DIR / "tiny_roma_v1_outdoor.pth", p3b.TINY_PTH_SHA256),
            (DL_DIR / "roma_outdoor.pth", "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba"),
            (DL_DIR / "dinov2_vitl14_pretrain.pth", "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428"),
        ]
        for path, sha in verified_sources:
            obj = load_verified_torch_checkpoint(path, sha)
            assert isinstance(obj, dict)
        print(f"Verified weights_only=True + source SHA-256 on all {len(verified_sources)} upstream checkpoints.")

        # 3. Convert SuperPoint 24 consecutive times and assert byte-identical registered SHA-256 every time.
        sp_sd = load_verified_torch_checkpoint(sp_pth, p2a.WEIGHT_SHA256["superpoint"])
        sp = SuperPoint.__new__(SuperPoint)
        torch.nn.Module.__init__(sp)
        sp.conf = types.SimpleNamespace(
            origin="center", descriptor_dim=256, nms_radius=4, max_num_keypoints=2048,
            detection_threshold=0.005, remove_borders=4,
        )
        sp.relu = torch.nn.ReLU(inplace=True)
        sp.pool = torch.nn.MaxPool2d(kernel_size=2, stride=2)
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        sp.conv1a = torch.nn.Conv2d(1, c1, 3, 1, 1); sp.conv1b = torch.nn.Conv2d(c1, c1, 3, 1, 1)
        sp.conv2a = torch.nn.Conv2d(c1, c2, 3, 1, 1); sp.conv2b = torch.nn.Conv2d(c2, c2, 3, 1, 1)
        sp.conv3a = torch.nn.Conv2d(c2, c3, 3, 1, 1); sp.conv3b = torch.nn.Conv2d(c3, c3, 3, 1, 1)
        sp.conv4a = torch.nn.Conv2d(c3, c4, 3, 1, 1); sp.conv4b = torch.nn.Conv2d(c4, c4, 3, 1, 1)
        sp.convPa = torch.nn.Conv2d(c4, c5, 3, 1, 1); sp.convPb = torch.nn.Conv2d(c5, 65, 1, 1, 0)
        sp.convDa = torch.nn.Conv2d(c4, c5, 3, 1, 1); sp.convDb = torch.nn.Conv2d(c5, 256, 1, 1, 0)
        sp.load_state_dict(sp_sd, strict=True)

        for i in range(24):
            out = tmp_dir / f"superpoint_{i}.safetensors"
            p2a.export_clean_safetensors("superpoint", sp.state_dict(), out)
            got = p2a.sha256_file(out)
            assert got == EXPECTED_SAFETENSORS_SHA256["superpoint"], (
                f"SuperPoint iter {i}: expected {EXPECTED_SAFETENSORS_SHA256['superpoint']}, got {got}"
            )
        print("Verified 24/24 SuperPoint conversions matched registered SHA-256 identically.")

        # 4. Verify deterministic exports for LightGlue / ALIKED / LoFTR / TinyRoMa match registered digests.
        for name, pth, sha, dim in (
            ("lightglue_superpoint", DL_DIR / "superpoint_lightglue.pth", p2a.WEIGHT_SHA256["lightglue_superpoint"], 256),
            ("lightglue_aliked", DL_DIR / "aliked_lightglue.pth", p2a.WEIGHT_SHA256["lightglue_aliked"], 128),
        ):
            lg = LightGlue(
                features=None, input_dim=dim, descriptor_dim=256, n_layers=9, num_heads=4,
                flash=False, depth_confidence=-1.0, width_confidence=-1.0, filter_threshold=0.1,
            )
            sd = load_verified_torch_checkpoint(pth, sha)
            for i in range(lg.conf.n_layers):
                sd = {k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn"): v for k, v in sd.items()}
                sd = {k.replace(f"cross_attn.{i}", f"transformers.{i}.cross_attn"): v for k, v in sd.items()}
            lg.load_state_dict(sd, strict=False)
            out_p = tmp_dir / f"{name}.safetensors"
            p2a.export_clean_safetensors(name, lg.state_dict(), out_p)
            assert p2a.sha256_file(out_p) == EXPECTED_SAFETENSORS_SHA256[name]

        for k in list(sys.modules):
            if k == "kornia" or k.startswith("kornia."):
                del sys.modules[k]
        p2b.install_shims()
        al = p2b.build_aliked_n16(DL_DIR / "aliked-n16.pth")
        out_al = tmp_dir / "aliked_n16.safetensors"
        p2b.export_clean_safetensors("aliked_n16", al.state_dict(), out_al)
        assert p2b.sha256_file(out_al) == EXPECTED_SAFETENSORS_SHA256["aliked_n16"]

        # Switch kornia shim cleanly for LoFTR
        for k in list(sys.modules):
            if k == "kornia" or k.startswith("kornia."):
                del sys.modules[k]
        p3a.install_shims()
        sys.path.insert(0, str(p3a.REF_DIR))
        from src.loftr import LoFTR, default_cfg  # type: ignore

        loftr_raw = load_verified_torch_checkpoint(DL_DIR / "loftr_outdoor.ckpt", p3a.LOFTR_CKPT_SHA256)
        loftr_sd = loftr_raw.get("state_dict", loftr_raw)
        loftr_clean = {(k[8:] if k.startswith("matcher.") else k): v for k, v in loftr_sd.items()}
        loftr = LoFTR(config=copy.deepcopy(default_cfg))
        loftr.load_state_dict(loftr_clean, strict=True)
        out_loftr = tmp_dir / "loftr_outdoor.safetensors"
        p3a.export_clean_safetensors("loftr_outdoor", loftr_clean, out_loftr)
        assert p3a.sha256_file(out_loftr) == EXPECTED_SAFETENSORS_SHA256["loftr_outdoor"]

        p3b.install_shims()
        tiny_mod = p3b.load_tiny_module(p3b.REF_DIR / "romatch" / "models" / "tiny.py")
        tiny_sd = load_verified_torch_checkpoint(DL_DIR / "tiny_roma_v1_outdoor.pth", p3b.TINY_PTH_SHA256)
        tiny = tiny_mod.TinyRoMa(xfeat=p3b.load_xfeat_module(), freeze_xfeat=False, exact_softmax=False)
        tiny.load_state_dict(tiny_sd, strict=True)
        out_tiny = tmp_dir / "tiny_roma.safetensors"
        p3b.export_clean_safetensors("tiny_roma_v1_outdoor", tiny.state_dict(), out_tiny)
        assert p3a.sha256_file(out_tiny) == EXPECTED_SAFETENSORS_SHA256["tiny_roma_v1_outdoor"]
        print("Verified byte-identical registered SHA-256 across all checkpoints.")


if __name__ == "__main__":
    main()
