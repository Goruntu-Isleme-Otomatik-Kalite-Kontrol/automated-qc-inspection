"""QC-003 stage 2: the 18 new configs (9 categories x cv/nn) wait for calibration."""
import pytest
import yaml

from src.evaluate import DEFAULT_BENCHMARK_CONFIGS, _LEGACY_BENCHMARK_CONFIGS
from src.pipeline import run_pipeline
from src.registry import benchmark_configs, get_category

NEW = ["capsule", "carpet", "grid", "leather", "pill", "tile", "toothbrush", "wood", "zipper"]
UNCENTRED = {"carpet", "grid", "leather", "tile", "wood", "zipper"}


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("track", ["cv", "nn"])
def test_new_config_skeleton(name, track):
    path = f"configs/{name}_{track}.yaml"
    cfg = _load(path)
    assert cfg["status"] == "pending_calibration"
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
        assert cfg["inspection"]["anomaly_threshold"] is None
    else:
        assert cfg["model"]["type"] == "statistical_cv"
        assert cfg["inspection"]["std_multiplier"] is None and cfg["inspection"]["min_abs_diff"] is None
    if get_category(name).kind == "texture":
        assert prep["centering"] == "none"


def test_all_thirty_caches_are_distinct():
    paths = benchmark_configs(include_pending=True)
    assert len(paths) == 30
    caches = [_load(p)["paths"]["reference_cache"] for p in paths]
    assert len(set(caches)) == 30


def test_pending_configs_are_left_out_of_benchmarks():
    assert DEFAULT_BENCHMARK_CONFIGS == _LEGACY_BENCHMARK_CONFIGS
    assert benchmark_configs() == _LEGACY_BENCHMARK_CONFIGS
    with pytest.raises(ValueError, match="pending calibration"):
        benchmark_configs(["carpet"])
    assert benchmark_configs(["carpet"], include_pending=True) == ["configs/carpet_cv.yaml", "configs/carpet_nn.yaml"]


@pytest.mark.parametrize("path", ["configs/carpet_cv.yaml", "configs/capsule_nn.yaml"])
def test_pipeline_refuses_pending_config(path):
    with pytest.raises(ValueError, match="pending calibration"):
        run_pipeline(path, save_outputs=False)
