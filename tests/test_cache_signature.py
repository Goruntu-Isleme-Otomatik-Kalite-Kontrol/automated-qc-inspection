"""QC-003: strict cache signatures (data, weights, preprocessing, algorithm) for both tracks."""
import cv2
import numpy as np
import pytest
import yaml

from src.cache_signature import compare, cv_signature, data_fingerprint, read_signature
from src.nn_detector import ResNetPatchFeatureExtractor, save_memory_bank
from src.pipeline import (
    get_nn_reference_from_config,
    get_statistical_reference_from_config,
    reference_cache_status,
)


def _write_images(folder, n=4, seed=0, size=64):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        img = np.full((size, size, 3), 220, np.uint8)
        cv2.circle(img, (size // 2, size // 2), size // 4, [int(v) for v in rng.integers(20, 80, 3)], -1)
        cv2.imwrite(str(folder / f"{i:03d}.png"), img)


def _cv_cfg(tmp_path, **extra):
    cfg = {
        "cache_policy": "strict",
        "paths": {"reference_dir": str(tmp_path / "train" / "good"), "reference_cache": str(tmp_path / "cache" / "x_cv_ref.npz")},
        "preprocessing": {"blur_kernel_size": 9, "bg_threshold": 210, "color_space": "lab", "bg_mode": "auto"},
        "model": {"type": "statistical_cv"},
    }
    cfg.update(extra)
    return cfg


def test_data_fingerprint_tracks_names_and_contents(tmp_path):
    _write_images(tmp_path / "d")
    a = data_fingerprint(tmp_path / "d")
    assert a["n_files"] == 4 and data_fingerprint(tmp_path / "d") == a
    cv2.imwrite(str(tmp_path / "d" / "001.png"), np.zeros((64, 64, 3), np.uint8))  # content change
    assert data_fingerprint(tmp_path / "d")["sha256"] != a["sha256"]
    assert data_fingerprint(tmp_path / "missing") is None


def test_strict_cv_cache_is_signed_reused_and_rejected_on_any_change(tmp_path, capsys):
    _write_images(tmp_path / "train" / "good")
    cfg = _cv_cfg(tmp_path)
    info = {}
    mean, std = get_statistical_reference_from_config(cfg, info=info)
    assert info["cache_built"] and info["build_s"] is not None
    sig = read_signature(cfg["paths"]["reference_cache"])
    assert sig["track"] == "cv" and sig["algorithm"].startswith("cv-ref/streaming") and sig["data"]["n_files"] == 4
    assert reference_cache_status(cfg) == (True, "signature verified")

    info = {}
    get_statistical_reference_from_config(cfg, info=info)
    assert info["cache_built"] is False  # reused

    other = _cv_cfg(tmp_path, preprocessing={**cfg["preprocessing"], "blur_kernel_size": 5})
    ok, reason = reference_cache_status(other)
    assert not ok and "preprocessing" in reason
    info = {}
    get_statistical_reference_from_config(other, info=info)  # rebuilt, not reused
    assert info["cache_built"] is True

    _write_images(tmp_path / "train" / "good", n=5, seed=3)  # training data changes
    ok, reason = reference_cache_status(other)
    assert not ok and "data" in reason


def test_strict_cache_without_reference_images(tmp_path):
    _write_images(tmp_path / "train" / "good")
    cfg = _cv_cfg(tmp_path)
    get_statistical_reference_from_config(cfg)
    gone = _cv_cfg(tmp_path, paths={**cfg["paths"], "reference_dir": str(tmp_path / "absent")})
    ok, reason = reference_cache_status(gone)
    assert ok and "unverified" in reason  # everything except the data is still checked
    with pytest.raises(FileNotFoundError):
        get_statistical_reference_from_config(_cv_cfg(tmp_path, paths={**gone["paths"], "reference_cache": str(tmp_path / "c2.npz")}))


def test_legacy_cache_is_rejected_by_a_strict_config(tmp_path):
    _write_images(tmp_path / "train" / "good")
    cfg = _cv_cfg(tmp_path)
    np.savez_compressed(tmp_path / "legacy.npz",  # a v2-style cache: no signature stored
                        mean_img=np.zeros((64, 64, 3), np.float32), std_img=np.ones((64, 64, 3), np.float32))
    cfg["paths"]["reference_cache"] = str(tmp_path / "legacy.npz")
    ok, reason = reference_cache_status(cfg)
    assert not ok and "no signature" in reason
    legacy_cfg = {k: v for k, v in cfg.items() if k != "cache_policy"}
    assert reference_cache_status(legacy_cfg) == (True, "legacy")  # old configs keep their behaviour


def test_compare_reports_the_differing_component():
    a = cv_signature({"kernel_size": 9}, {"sha256": "x", "n_files": 1})
    assert compare(a, a) == (True, "signature verified")
    b = cv_signature({"kernel_size": 9}, {"sha256": "y", "n_files": 1})
    ok, reason = compare(a, b)
    assert not ok and reason.endswith("data")


def test_strict_nn_bank_signature_includes_weights_and_rejects_seed_change(tmp_path):
    _write_images(tmp_path / "train" / "good", n=3)
    cfg = {
        "cache_policy": "strict",
        "paths": {"reference_dir": str(tmp_path / "train" / "good"), "reference_cache": str(tmp_path / "x_nn_bank.npz")},
        "preprocessing": {"blur_kernel_size": 9, "bg_mode": "auto", "use_clahe": False, "target_size": [64, 64]},
        "model": {"type": "nn_resnet", "max_patches": 50, "bank_seed": 42},
    }
    ex = ResNetPatchFeatureExtractor(device="cpu")
    info = {}
    bank = get_nn_reference_from_config(cfg, ex, info=info)
    assert bank.shape == (50, 384) and info["cache_built"]
    sig = read_signature(cfg["paths"]["reference_cache"])
    assert sig["weights"]["file"].startswith("resnet18-") and len(sig["weights"]["params_sha256"]) == 64
    assert sig["preprocessing"]["centering"] == "centroid" and sig["bank_seed"] == 42
    assert reference_cache_status(cfg, ex) == (True, "signature verified")
    with pytest.raises(ValueError):
        reference_cache_status(cfg)  # a strict NN check needs the extractor
    reseeded = {**cfg, "model": {**cfg["model"], "bank_seed": 1}}
    ok, reason = reference_cache_status(reseeded, ex)
    assert not ok and "bank_seed" in reason


def test_legacy_nn_bank_still_loads_without_signature(tmp_path):
    path = tmp_path / "old_bank.npz"
    save_memory_bank(path, np.zeros((5, 384), np.float32))
    cfg = {"paths": {"reference_dir": str(tmp_path / "none"), "reference_cache": str(path)},
           "preprocessing": {"blur_kernel_size": 9, "target_size": [224, 224]}, "model": {"type": "nn_resnet"}}
    assert reference_cache_status(cfg) == (True, "legacy")
