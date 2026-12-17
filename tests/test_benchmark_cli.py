"""QC-003: versioned benchmark runs (outputs, provenance, no overwriting) on a tiny synthetic category."""
import csv
import json

import cv2
import numpy as np
import pytest
import yaml

from src.benchmark import SUMMARY_FIELDS, run_suite
from src.evaluate import run_benchmark_suite


def _dataset(root):
    rng = np.random.default_rng(0)

    def part(i):
        img = np.full((64, 64, 3), 215, np.uint8)
        cv2.circle(img, (32, 32), 14, (60, 80, 100), -1)
        return np.clip(img.astype(int) + rng.integers(-4, 5, img.shape), 0, 255).astype(np.uint8)

    for sub, n in (("train/good", 6), ("test/good", 3), ("test/spot", 3)):
        (root / sub).mkdir(parents=True)
        for i in range(n):
            img = part(i)
            if sub == "test/spot":
                cv2.rectangle(img, (26, 26), (38, 38), (255, 255, 255), -1)
                (root / "ground_truth" / "spot").mkdir(parents=True, exist_ok=True)
                mask = np.zeros((64, 64), np.uint8)
                cv2.rectangle(mask, (26, 26), (38, 38), 255, -1)
                cv2.imwrite(str(root / "ground_truth" / "spot" / f"{i:03d}_mask.png"), mask)
            cv2.imwrite(str(root / sub / f"{i:03d}.png"), img)


def _config(tmp_path, track):
    root = tmp_path / "toy"
    paths = {"reference_dir": str(root / "train/good"), "reference_cache": str(tmp_path / "cache" / f"toy_{track}.npz"),
             "input_dir": str(root / "test/good"), "output_dir": str(tmp_path / "out"), "report_csv": str(tmp_path / "r.csv"),
             "test_root_dir": str(root / "test"), "ground_truth_dir": str(root / "ground_truth")}
    if track == "cv":
        cfg = {"cache_policy": "strict", "paths": paths, "model": {"type": "statistical_cv"},
               "preprocessing": {"blur_kernel_size": 3, "bg_threshold": 210, "color_space": "lab", "bg_mode": "auto"},
               "inspection": {"std_multiplier": 3.0, "min_abs_diff": 15, "min_defect_area_px": 20}}
    else:
        cfg = {"cache_policy": "strict", "paths": paths, "model": {"type": "nn_resnet", "max_patches": 200, "bank_seed": 42},
               "preprocessing": {"blur_kernel_size": 9, "bg_mode": "auto", "use_clahe": False, "target_size": [64, 64]},
               "inspection": {"anomaly_threshold": 0.6, "min_defect_area_px": 10, "morph_kernel_size": 3}}
    path = tmp_path / f"toy_{track}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return str(path)


@pytest.fixture()
def toy(tmp_path):
    _dataset(tmp_path / "toy")
    return tmp_path


def test_run_writes_all_outputs_and_refuses_to_overwrite(toy):
    configs = [_config(toy, "cv"), _config(toy, "nn")]
    out = toy / "run1"
    results = run_suite(configs, out, device="cpu", coords="v3", isolate=False)
    assert {p.name for p in out.iterdir()} == {"environment.json", "configs", "summary.csv", "per_image.csv"}
    env = json.loads((out / "environment.json").read_text())
    for key in ("python", "opencv", "torch", "torchvision", "cuda_build", "git_commit", "coords", "configs"):
        assert key in env
    rows = list(csv.DictReader(open(out / "summary.csv")))
    assert [r["config"] for r in rows] == ["toy_cv", "toy_nn"] and list(rows[0].keys()) == SUMMARY_FIELDS
    for r in results:
        assert r["coords"] == "v3" and r["metrics"]["n_images"] == 6
        assert r["metrics"]["auroc_pct"] is not None
        assert r["cache_built"] is True and r["build_s"] > 0 and r["data_sha256"]
        assert r["test_data"]["n_files"] == 6 and r["ground_truth"]["n_files"] == 3
    assert sum(1 for _ in open(out / "per_image.csv")) == 1 + 12
    with pytest.raises(FileExistsError):
        run_suite(configs, out, device="cpu", isolate=False)


def test_isolated_child_process_and_coordinate_versions(toy):
    cfg = _config(toy, "cv")
    v2 = run_suite([cfg], toy / "v2", coords="v2", isolate=True)[0]
    v3 = run_suite([cfg], toy / "v3", coords="v3", isolate=True)[0]
    assert v2["peak_ram_mb"] is not None and v2["coords"] == "v2" and v3["coords"] == "v3"
    # decisions do not depend on the coordinate version; only localisation does
    for a, b in zip(v2["records"], v3["records"]):
        assert a["status"] == b["status"] and a["score"] == b["score"]


def test_legacy_summary_is_not_overwritten(tmp_path):
    existing = tmp_path / "benchmark_summary.csv"
    existing.write_text("config\nold\n")
    with pytest.raises(FileExistsError):
        run_benchmark_suite(["configs/does_not_matter.yaml"], summary_csv=str(existing))
    assert existing.read_text() == "config\nold\n"
