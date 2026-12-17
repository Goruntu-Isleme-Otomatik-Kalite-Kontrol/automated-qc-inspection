"""QC-003 stage 2: calibration on train/good only (both tracks), budget rule and reports."""
import json

import cv2
import numpy as np
import pytest
import torch

import src.calibrate as cal
from src.calibrate import (
    DIAGNOSTIC_NOTE,
    _write_new,
    calibrate_cv,
    calibrate_nn,
    category_kind,
    cv_ood_limits,
    false_alarm_budget,
    nn_ood_limits,
    split_train,
    subset_fingerprint,
)
from src.ood import DEFAULT_OOD_CV, DEFAULT_OOD_NN


def _write_texture_dir(folder, n=10, size=96, seed=0):
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i in range(n):
        noise = rng.integers(100, 140, size=(size, size, 3), dtype=np.uint8)
        cv2.imwrite(str(folder / f"{i:03d}.png"), cv2.GaussianBlur(noise, (5, 5), 0))
    return folder


def _cfg(tmp_path, track, **calibration):
    train = tmp_path / "train" / "good"
    if not train.exists():
        _write_texture_dir(train)
    cfg = {
        "paths": {
            "reference_dir": str(train),
            "input_dir": str(tmp_path / "test_does_not_exist" / "good"),
            "test_root_dir": str(tmp_path / "test_does_not_exist"),
            "ground_truth_dir": str(tmp_path / "gt_does_not_exist"),
        },
        "calibration": calibration,
    }
    if track == "nn":
        cfg["model"] = {"type": "nn_resnet", "max_patches": 500, "bank_seed": 42}
        cfg["preprocessing"] = {"blur_kernel_size": 5, "bg_mode": "auto", "use_clahe": False,
                                "centering": "none", "target_size": [224, 224]}
        cfg["inspection"] = {"anomaly_threshold": None, "min_defect_area_px": 120, "morph_kernel_size": 5}
    else:
        cfg["model"] = {"type": "statistical_cv"}
        cfg["preprocessing"] = {"blur_kernel_size": 5, "bg_threshold": 210, "color_space": "lab",
                                "bg_mode": "auto", "use_clahe": False, "centering": "none"}
        cfg["inspection"] = {"std_multiplier": None, "min_abs_diff": None, "min_defect_area_px": 160}
    return cfg


class FakeExtractor:
    """Mean colour of each 8x8 cell as a 3-d patch vector: fast, no weights, deterministic."""

    device = "cpu"

    def extract_patches(self, rgb):
        cells = cv2.resize(rgb, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return torch.from_numpy(cells.reshape(-1, 3)), (28, 28)


@pytest.fixture
def no_test_reads(monkeypatch):
    """Fail if calibration opens anything outside the training folder."""
    real = cal.load_images

    def guarded(folder, *a, **k):
        assert "test" not in str(folder).split("train")[-1], f"calibration read {folder}"
        assert "train" in str(folder), f"calibration read {folder}"
        return real(folder, *a, **k)

    monkeypatch.setattr(cal, "load_images", guarded)


def test_split_is_deterministic_and_disjoint():
    fit, val = split_train(320, 42, 0.2)
    fit2, val2 = split_train(320, 42, 0.2)
    assert np.array_equal(fit, fit2) and np.array_equal(val, val2)
    assert len(val) == 64 and len(fit) == 256
    assert set(fit).isdisjoint(val) and set(fit) | set(val) == set(range(320))
    assert not np.array_equal(split_train(320, 7, 0.2)[1], val)


@pytest.mark.parametrize("n, expected", [(1, 0), (12, 0), (19, 0), (20, 1), (64, 3), (73, 3), (80, 4)])
def test_budget_is_floor_without_minimum_of_one(n, expected):
    assert false_alarm_budget(0.05, n) == expected


def test_ood_limits_never_tighter_than_defaults_and_texture_disables_fg():
    tiny = [{"area_ratio": 0.0, "mean_score": 0.1, "p90_score": 0.1, "peak_score": 0.2, "fg_ratio": 0.3}]
    obj, _ = nn_ood_limits(tiny, "object")
    for k in ("max_area_ratio", "max_mean_score", "max_p90_score", "max_peak_score", "max_fg_ratio"):
        assert obj[k] >= DEFAULT_OOD_NN[k]
    assert obj["min_fg_ratio"] <= DEFAULT_OOD_NN["min_fg_ratio"]
    tex, _ = nn_ood_limits(tiny, "texture")
    assert (tex["min_fg_ratio"], tex["max_fg_ratio"]) == (0.0, 1.0)
    big = [{"area_ratio": 0.6, "mean_score": 0.7, "p90_score": 0.9, "peak_score": 1.2, "fg_ratio": 0.9}]
    wide, worst = nn_ood_limits(big, "object")
    assert wide["max_peak_score"] == pytest.approx(1.44) and worst["max_peak_score"] == 1.2
    assert wide["max_fg_ratio"] == 0.95  # capped
    cv_lim, _ = cv_ood_limits([{"area_ratio": 0.0, "mean_diff": 1.0, "aspect_diff": 0.0}])
    assert cv_lim == DEFAULT_OOD_CV


def test_subset_fingerprint_depends_on_names_and_content(tmp_path):
    d = _write_texture_dir(tmp_path / "train" / "good", n=3)
    names = ["000.png", "001.png"]
    first = subset_fingerprint(d, names)
    assert first == subset_fingerprint(d, names) and len(first) == 64
    assert first != subset_fingerprint(d, ["000.png", "002.png"])
    cv2.imwrite(str(d / "001.png"), np.zeros((96, 96, 3), np.uint8))
    assert first != subset_fingerprint(d, names)


def test_cv_calibration_texture(tmp_path, no_test_reads):
    report = calibrate_cv(_cfg(tmp_path, "cv"), kind="texture", diagnostic=True)
    split = report["split"]
    assert split["n_train"] == 10 and split["n_heldout"] == 2 and split["n_fit"] == 8
    assert set(split["fit_files"]).isdisjoint(split["heldout_files"])
    assert all(len(split[k]) == 64 for k in ("fit_sha256", "heldout_sha256", "all_sha256"))
    assert report["fp_budget_images"] == 0
    assert report["threshold_found"] is True
    assert report["min_abs_diff"] == 22 and report["std_multiplier"] == 2.5
    assert report["config_values"]["inspection"] == {"std_multiplier": 2.5, "min_abs_diff": 22}
    assert report["diagnostic_full_reference"]["note"] == DIAGNOSTIC_NOTE
    json.dumps(report)  # serialisable


def test_cv_no_value_meets_budget_is_reported_not_raised(tmp_path, no_test_reads):
    cfg = _cfg(tmp_path, "cv", min_abs_diff_grid=[0], std_multiplier_grid=[0.0])
    cfg["inspection"]["min_defect_area_px"] = 1
    report = calibrate_cv(cfg, kind="texture")
    assert report["threshold_found"] is False
    assert report["min_abs_diff"] is None and report["std_multiplier"] is None
    assert report["config_values"] is None and report["ood"] is None


def test_nn_calibration_with_fake_extractor(tmp_path, no_test_reads):
    report = calibrate_nn(_cfg(tmp_path, "nn"), extractor=FakeExtractor(), kind="texture", diagnostic=True)
    assert report["threshold_found"] is True and report["anomaly_threshold"] == 0.30
    assert report["fp_budget_images"] == 0
    assert (report["ood"]["min_fg_ratio"], report["ood"]["max_fg_ratio"]) == (0.0, 1.0)
    assert report["config_values"]["inspection"] == {"anomaly_threshold": 0.30}
    assert report["diagnostic_full_reference"]["note"] == DIAGNOSTIC_NOTE
    assert report["split"]["heldout_files"] and report["split"]["heldout_sha256"]
    json.dumps(report)


def test_nn_threshold_not_found(tmp_path, no_test_reads):
    cfg = _cfg(tmp_path, "nn", threshold_grid=[0.0, 0.0001, 0.01])
    cfg["inspection"]["min_defect_area_px"] = 1
    cfg["model"]["max_patches"] = 1  # one bank vector: every held-out patch is far
    report = calibrate_nn(cfg, extractor=FakeExtractor())
    assert report["threshold_found"] is False and report["anomaly_threshold"] is None
    assert report["ood"] is None and report["config_values"] is None


def test_reports_are_never_overwritten(tmp_path):
    out = tmp_path / "r.json"
    _write_new(out, "{}")
    with pytest.raises(FileExistsError):
        _write_new(out, "{}")
    assert out.read_text() == "{}"


def test_category_kind_from_registry():
    assert category_kind("configs/carpet_nn.yaml") == "texture"
    assert category_kind("configs/zipper_cv.yaml") == "object"
    assert category_kind("configs/screw_nn.yaml") == "object"


def test_committed_screw_report_matches_config():
    """Non-pending configs carry the values of their committed calibration report."""
    import yaml

    with open("results/calibration/screw_nn_seed42.json", encoding="utf-8") as f:
        report = json.load(f)
    with open("configs/screw_nn.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["inspection"]["anomaly_threshold"] == report["anomaly_threshold"]
    assert cfg["ood"] == report["ood"]


def test_report_names():
    nn = {"config": "configs/carpet_nn.yaml", "track": "nn", "bank_seed": 7, "calibration": {"split_seed": 42}}
    cv = {"config": "configs/carpet_cv.yaml", "track": "cv", "calibration": {"split_seed": 42}}
    assert cal._report_name(nn) == "carpet_nn_seed7.json"
    assert cal._report_name(cv) == "carpet_cv_split42.json"
