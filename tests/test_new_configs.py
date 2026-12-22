"""QC-003: the 18 configs of the nine new categories (9 x cv/nn), calibrated in stage 2b."""
import json
import shutil

import pytest
import yaml

from src.evaluate import DEFAULT_BENCHMARK_CONFIGS, _LEGACY_BENCHMARK_CONFIGS
from src.pipeline import run_pipeline
from src.registry import benchmark_configs, get_category

NEW = ["capsule", "carpet", "grid", "leather", "pill", "tile", "toothbrush", "wood", "zipper"]
UNCENTRED = {"carpet", "grid", "leather", "tile", "wood", "zipper"}
REPORTS = "results/calibration/qc003_20261217_070744"


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _report(name, track, device="cuda"):
    stem = f"{name}_{track}_seed42.json" if track == "nn" else f"{name}_{track}_split42.json"
    with open(f"{REPORTS}_spark_{device}/{stem}", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("track", ["cv", "nn"])
def test_new_config_settings(name, track):
    path = f"configs/{name}_{track}.yaml"
    cfg = _load(path)
    assert "status" not in cfg
    assert cfg["cache_policy"] == "strict"
    assert cfg["paths"]["reference_dir"] == f"data/raw/{name}/train/good"
    assert cfg["paths"]["test_root_dir"] == f"data/raw/{name}/test"
    expected_cache = f"data/cache/{name}_{'nn_bank' if track == 'nn' else 'cv_ref'}.npz"
    assert cfg["paths"]["reference_cache"] == expected_cache
    prep = cfg["preprocessing"]
    assert prep["centering"] == ("none" if name in UNCENTRED else "centroid")
    assert not prep.get("align_rotation", False) and "strip_half_height_ratio" not in prep
    assert prep["use_clahe"] is False
    if track == "nn":
        assert cfg["model"] == {"type": "nn_resnet", "max_patches": 15000, "bank_seed": 42}
        assert prep["target_size"] == [224, 224]
    else:
        assert cfg["model"]["type"] == "statistical_cv"
    if get_category(name).kind == "texture" and track == "nn":
        assert (cfg["ood"]["min_fg_ratio"], cfg["ood"]["max_fg_ratio"]) == (0.0, 1.0)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("track", ["cv", "nn"])
def test_config_values_come_from_the_committed_report(name, track):
    """Thresholds and OOD limits are exactly the report's values; the report used train/good only."""
    path = f"configs/{name}_{track}.yaml"
    cfg, rep = _load(path), _report(name, track)
    assert rep["config"] == path and rep["threshold_found"] is True
    for key, value in rep["config_values"]["inspection"].items():
        assert cfg["inspection"][key] == value, key
    assert cfg["ood"] == rep["config_values"]["ood"]
    assert rep["split"]["reference_dir"] == f"data/raw/{name}/train/good"
    assert set(rep["split"]["fit_files"]).isdisjoint(rep["split"]["heldout_files"])
    assert len(rep["split"]["heldout_files"]) == rep["split"]["n_heldout"] > 0
    assert len(rep["split"]["all_sha256"]) == 64
    assert rep["category_kind"] == get_category(name).kind
    if track == "nn":
        assert _report(name, track, "cpu")["config_values"] == rep["config_values"]


def test_all_thirty_caches_are_distinct():
    paths = benchmark_configs()
    assert len(paths) == 30
    caches = [_load(p)["paths"]["reference_cache"] for p in paths]
    assert len(set(caches)) == 30


def test_benchmark_list_now_covers_all_categories_with_legacy_order_first():
    assert len(DEFAULT_BENCHMARK_CONFIGS) == 30
    assert DEFAULT_BENCHMARK_CONFIGS[:12] == _LEGACY_BENCHMARK_CONFIGS


def _pending_copy(tmp_path, name="carpet"):
    """A config folder where <name> is back to 'pending calibration'."""
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for track in ("cv", "nn"):
        cfg = _load(f"configs/{name}_{track}.yaml")
        cfg["status"] = "pending_calibration"
        cfg["inspection"] = {k: None if k in ("anomaly_threshold", "std_multiplier", "min_abs_diff") else v
                             for k, v in cfg["inspection"].items()}
        (cfg_dir / f"{name}_{track}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    shutil.copy("configs/screw_cv.yaml", cfg_dir / "screw_cv.yaml")
    return cfg_dir


def test_pending_configs_are_left_out_of_benchmarks(tmp_path):
    cfg_dir = _pending_copy(tmp_path)
    assert benchmark_configs(config_dir=cfg_dir) == [str(cfg_dir / "screw_cv.yaml")]
    with pytest.raises(ValueError, match="pending calibration"):
        benchmark_configs(["carpet"], config_dir=cfg_dir)
    assert benchmark_configs(["carpet"], config_dir=cfg_dir, include_pending=True) == [
        str(cfg_dir / "carpet_cv.yaml"), str(cfg_dir / "carpet_nn.yaml")]


@pytest.mark.parametrize("track", ["cv", "nn"])
def test_pipeline_refuses_pending_config(tmp_path, track):
    cfg_dir = _pending_copy(tmp_path)
    with pytest.raises(ValueError, match="pending calibration"):
        run_pipeline(str(cfg_dir / f"carpet_{track}.yaml"), save_outputs=False)
