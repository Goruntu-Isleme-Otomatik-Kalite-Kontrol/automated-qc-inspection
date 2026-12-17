"""Signatures that tie a reference cache to everything it was computed from (QC-003).

A config opts in with `cache_policy: strict`. Its cache file then stores a signature made of:
  - data:      SHA-256 fingerprint of the reference images (file names + contents),
  - weights:   the backbone weights' name and a SHA-256 of the parameters actually used (NN),
  - preprocessing: every preprocessing setting,
  - algorithm: a version tag of the bank sampling / reference statistics code.
A strict cache is used only when the stored signature equals the expected one. Configs
without `cache_policy: strict` keep their existing (legacy) behaviour.
"""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SIGNATURE_FORMAT = "qc-cache/v3"
NN_BANK_ALGORITHM = "nn-bank/random-subsample-v1"
CV_REF_ALGORITHM_STACK = "cv-ref/stack-float32-v1"  # legacy np.stack mean/std (old configs)
CV_REF_ALGORITHM_STREAM = "cv-ref/streaming-float64-v1"  # running float64 sums (new configs)
NN_BACKBONE = "resnet18:layer2+layer3"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def cache_policy(cfg: dict) -> str:
    """'strict' when the config opts in, else 'legacy' (the behaviour of the original 12 configs)."""
    return "strict" if str(cfg.get("cache_policy", "legacy")).lower() == "strict" else "legacy"


def _image_files(folder: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*.*"
    return sorted(p for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


@lru_cache(maxsize=256)
def _fingerprint_cached(folder: str, recursive: bool, stat_key: tuple) -> tuple[str, int]:
    root = Path(folder)
    digest = hashlib.sha256()
    files = _image_files(root, recursive)
    for p in files:
        digest.update(p.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(p.read_bytes()).digest())
    return digest.hexdigest(), len(files)


def data_fingerprint(folder: str | Path, recursive: bool = False) -> dict | None:
    """SHA-256 over sorted relative file names and file contents; None if the folder is missing.

    recursive=False matches src.acquisition.load_images (the files a reference is built from).
    Results are memoised per process and recomputed when any file's size or mtime changes.
    """
    root = Path(folder)
    if not root.is_dir():
        return None
    stat_key = tuple(
        (p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
        for p in _image_files(root, recursive)
    )
    sha, n = _fingerprint_cached(str(root.resolve()), recursive, stat_key)
    return {"sha256": sha, "n_files": n}


def weights_fingerprint(extractor) -> dict:
    """Name of the torchvision weights and a SHA-256 of the backbone parameters in use."""
    cached = getattr(extractor, "_qc_weights_fingerprint", None)
    if cached is not None:
        return cached
    from torchvision import models

    weights = models.ResNet18_Weights.DEFAULT
    digest = hashlib.sha256()
    state = extractor.state_dict()
    for key in sorted(k for k in state if k not in ("mean", "std")):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    fp = {"name": str(weights), "file": weights.url.rsplit("/", 1)[-1], "params_sha256": digest.hexdigest()}
    extractor._qc_weights_fingerprint = fp
    return fp


def nn_signature(prep_kwargs: dict, model_cfg: dict, weights: dict, data: dict | None) -> dict:
    prep = dict(prep_kwargs)
    prep["target_size"] = list(prep["target_size"])
    return {
        "format": SIGNATURE_FORMAT,
        "track": "nn",
        "algorithm": NN_BANK_ALGORITHM,
        "backbone": NN_BACKBONE,
        "weights": weights,
        "preprocessing": prep,
        "max_patches": int(model_cfg.get("max_patches", 15000)),
        "bank_seed": int(model_cfg.get("bank_seed", 42)),
        "data": data,
    }


def cv_signature(prep_kwargs: dict, data: dict | None) -> dict:
    return {
        "format": SIGNATURE_FORMAT,
        "track": "cv",
        "algorithm": CV_REF_ALGORITHM_STREAM,
        "preprocessing": dict(prep_kwargs),
        "data": data,
    }


def compare(stored: dict | None, expected: dict) -> tuple[bool, str]:
    """(usable, reason). With expected['data'] None (reference images not available here),
    everything except the data fingerprint is compared and the reason says so."""
    if stored is None:
        return False, "no signature in cache (built by a legacy config or an older version)"
    if expected.get("data") is None:
        rest = {k: v for k, v in expected.items() if k != "data"}
        stored_rest = {k: v for k, v in stored.items() if k != "data"}
        if stored_rest != rest:
            return False, "signature mismatch: " + ", ".join(sorted(k for k in rest if stored_rest.get(k) != rest[k]))
        return True, "data fingerprint unverified (reference images not available)"
    if stored != expected:
        keys = sorted(set(stored) | set(expected))
        return False, "signature mismatch: " + ", ".join(k for k in keys if stored.get(k) != expected.get(k))
    return True, "signature verified"


def read_signature(cache_path: str | Path) -> dict | None:
    with np.load(cache_path) as data:
        if "metadata_json" not in data.files:
            return None
        return json.loads(str(data["metadata_json"]))


def encode_signature(signature: dict) -> np.ndarray:
    return np.array(json.dumps(signature, sort_keys=True))
