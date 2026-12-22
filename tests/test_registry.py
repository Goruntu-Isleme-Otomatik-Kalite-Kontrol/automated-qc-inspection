"""QC-003: central category registry and config / cache isolation."""
import yaml

from src.evaluate import DEFAULT_BENCHMARK_CONFIGS, _LEGACY_BENCHMARK_CONFIGS
from src.registry import benchmark_configs, categories, get_category

NEW = ["capsule", "carpet", "grid", "leather", "pill", "tile", "toothbrush", "wood", "zipper"]


def test_fifteen_unique_categories():
    cats = categories()
    names = [c.name for c in cats]
    assert len(names) == 15 and len(set(names)) == 15
    assert set(NEW) <= set(names)
    assert {c.name for c in cats if c.kind == "texture"} == {"carpet", "grid", "leather", "tile", "wood"}


def test_existing_order_and_labels_are_kept():
    first = [c.display_label for c in categories()[:6]]
    assert first == ["Şişe (bottle)", "Metal Somun (metal_nut)", "Fındık (hazelnut)",
                     "Kablo (cable)", "Transistör (transistor)", "Vida (screw)"]
    assert get_category("carpet").kind == "texture"


def test_legacy_configs_keep_their_place_in_the_benchmark_list():
    assert DEFAULT_BENCHMARK_CONFIGS[: len(_LEGACY_BENCHMARK_CONFIGS)] == _LEGACY_BENCHMARK_CONFIGS
    assert benchmark_configs(["screw"]) == ["configs/screw_cv.yaml", "configs/screw_nn.yaml"]
    assert benchmark_configs(["screw"], ["nn"]) == ["configs/screw_nn.yaml"]


def test_every_existing_config_has_its_own_cache_and_paths():
    caches = {}
    for path in benchmark_configs():
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cache = cfg["paths"]["reference_cache"]
        assert cache not in caches, f"{path} shares its cache with {caches.get(cache)}"
        caches[cache] = path
        name = path.split("/")[-1].rsplit("_", 1)[0]
        assert f"data/raw/{name}/" in cfg["paths"]["test_root_dir"] + "/"
        assert (cfg.get("model", {}).get("type") == "nn_resnet") == path.endswith("_nn.yaml")
