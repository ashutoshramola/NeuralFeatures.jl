"""Deterministic SafeTensors export and verified restricted checkpoint loading."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path
from typing import Mapping

import torch
from safetensors.torch import save_file


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> str:
    actual = sha256_file(path)
    expected = expected_sha256.lower()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {path}: expected {expected}, got {actual}")
    return actual


def load_verified_torch_checkpoint(path: Path, expected_sha256: str):
    verify_sha256(path, expected_sha256)
    return torch.load(path, map_location="cpu", weights_only=True)


def save_deterministic_safetensors(
    tensors: Mapping[str, torch.Tensor],
    out_path: Path,
    metadata: Mapping[str, str] | None = None,
) -> str:
    """Serialize tensors to SafeTensors with deterministic header and metadata ordering.

    Note: `safetensors.torch.save_file` serializes `__metadata__` via an internal hash map
    whose iteration order is randomized per process. We normalize the JSON header while
    preserving the caller's exact `metadata` key insertion order and sorting tensor keys by
    `(data_offsets[0], key)` so repeated exports produce byte-identical SHA-256 digests.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = {str(k): str(v) for k, v in metadata.items()} if metadata else None

    with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=f".{out_path.name}.raw.", delete=False) as tf_raw:
        raw_path = Path(tf_raw.name)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=f".{out_path.name}.tmp.", delete=False) as tf_out:
        tmp_out = Path(tf_out.name)

    try:
        save_file(dict(tensors), str(raw_path), metadata=meta_dict)

        with raw_path.open("rb") as src:
            hdr_len = struct.unpack("<Q", src.read(8))[0]
            hdr = json.loads(src.read(hdr_len).decode("utf-8"))

            canonical_hdr: dict[str, object] = {}
            if meta_dict is not None:
                raw_meta = hdr.get("__metadata__", {})
                canonical_hdr["__metadata__"] = {k: raw_meta[k] for k in meta_dict.keys()}

            tensor_items = sorted(
                ((k, v) for k, v in hdr.items() if k != "__metadata__"),
                key=lambda item: (item[1]["data_offsets"][0], item[0]),
            )
            for k, v in tensor_items:
                canonical_hdr[k] = v

            hdr_bytes = json.dumps(canonical_hdr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad

            with tmp_out.open("wb") as dst:
                dst.write(struct.pack("<Q", len(hdr_bytes)))
                dst.write(hdr_bytes)
                while chunk := src.read(4 << 20):
                    dst.write(chunk)

        os.replace(tmp_out, out_path)
    finally:
        if raw_path.exists():
            raw_path.unlink()
        if tmp_out.exists():
            tmp_out.unlink()

    return sha256_file(out_path)
