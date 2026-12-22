"""QC-003 stage 3: the HMI uses the benchmark's inspection path (src.pipeline.Inspector)."""
import cv2
import numpy as np
import pytest
import torch
import yaml

from src.hmi import CV_SLIDER, NN_SLIDER, inspect_for_hmi
from src.hmi_latency import measure_config, sample_test_images
from src.pipeline import Inspector
from src.registry import benchmark_configs, categories, hmi_categories

DEFECT = (70, 40, 20, 20)  # x, y, w, h in the original image


class FakeExtractor:
    """Mean colour of each cell of a 28x28 grid as the patch vector: fast, no weights."""

    device = "cpu"
    _qc_weights_fingerprint = {"name": "fake", "file": None, "params_sha256": "0" * 64}

    def extract_patches(self, rgb):
        cells = cv2.resize(rgb, (28, 28), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return torch.from_numpy(cells.reshape(-1, 3)), (28, 28)


def _texture(rng, size=128):
    noise = rng.integers(110, 140, size=(size, size, 3), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (5, 5), 0)


def _object(rng, centre, size=160):
    img = np.full((size, size, 3), 245, np.uint8)
    disc = np.zeros((size, size), np.uint8)
    cv2.circle(disc, centre, 40, 255, -1)
    tex = rng.integers(90, 110, size=(size, size, 3), dtype=np.uint8)
    img[disc > 0] = tex[disc > 0]
    return img


def _with_defect(img, box=DEFECT):
    out = img.copy()
    x, y, w, h = box
    out[y:y + h, x:x + w] = (20, 20, 200)
    return out


def _overlaps(box, ref, min_iou=0.3):
    ax, ay, aw, ah = box
    bx, by, bw, bh = ref
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter) >= min_iou


def _cfg(tmp_path, track, centering, train_images):
    train = tmp_path / "train" / "good"
    train.mkdir(parents=True, exist_ok=True)
    for i, img in enumerate(train_images):
        cv2.imwrite(str(train / f"{i:03d}.png"), img)
    test = tmp_path / "test" / "bad"
    test.mkdir(parents=True, exist_ok=True)
    paths = {"reference_dir": str(train), "reference_cache": str(tmp_path / f"ref_{track}.npz"),
             "input_dir": str(test), "test_root_dir": str(tmp_path / "test")}
    if track == "nn":
        return {"model": {"type": "nn_resnet", "max_patches": 5000, "bank_seed": 42}, "paths": paths,
                "preprocessing": {"blur_kernel_size": 3, "bg_mode": "auto", "use_clahe": False,
                                  "centering": centering, "target_size": [224, 224]},
                "inspection": {"anomaly_threshold": 0.2, "min_defect_area_px": 120, "morph_kernel_size": 5},
                "ood": {"min_fg_ratio": 0.0, "max_fg_ratio": 1.0, "max_area_ratio": 1.0,
                        "max_mean_score": 9.0, "max_p90_score": 9.0, "max_peak_score": 9.0}}
    return {"model": {"type": "statistical_cv"}, "paths": paths,
            "preprocessing": {"blur_kernel_size": 3, "bg_threshold": 210, "color_space": "lab",
                              "bg_mode": "auto", "use_clahe": False, "centering": centering},
            "inspection": {"std_multiplier": 3.0, "min_abs_diff": 22, "min_defect_area_px": 50}}


def test_hmi_lists_every_calibrated_category_in_registry_order():
    assert [c.name for c in hmi_categories()] == [c.name for c in categories()]
    assert hmi_categories()[0].display_label == "Şişe (bottle)"


def test_hmi_hides_categories_whose_config_is_missing_or_pending(tmp_path):
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    for t in ("cv", "nn"):
        (cfg_dir / f"screw_{t}.yaml").write_text((open(f"configs/screw_{t}.yaml", encoding="utf-8")).read(), encoding="utf-8")
        cfg = yaml.safe_load(open(f"configs/carpet_{t}.yaml", encoding="utf-8"))
        cfg["status"] = "pending_calibration"
        (cfg_dir / f"carpet_{t}.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    (cfg_dir / "tile_cv.yaml").write_text(open("configs/tile_cv.yaml", encoding="utf-8").read(), encoding="utf-8")
    assert [c.name for c in hmi_categories(config_dir=cfg_dir)] == ["screw"]


def test_every_calibrated_threshold_fits_the_hmi_sliders():
    for path in benchmark_configs():
        cfg = yaml.safe_load(open(path, encoding="utf-8"))
        if path.endswith("_nn.yaml"):
            assert NN_SLIDER[0] <= cfg["inspection"]["anomaly_threshold"] <= NN_SLIDER[1], path
        else:
            assert CV_SLIDER[0] <= cfg["inspection"]["std_multiplier"] <= CV_SLIDER[1], path


@pytest.mark.parametrize("track", ["cv", "nn"])
def test_uncentred_texture_box_lands_on_the_defect(tmp_path, track):
    rng = np.random.default_rng(0)
    cfg = _cfg(tmp_path, track, "none", [_texture(rng) for _ in range(8)])
    insp = Inspector(cfg, extractor=FakeExtractor() if track == "nn" else None)
    img = _with_defect(_texture(rng))
    out = inspect_for_hmi(img, insp, cfg["inspection"]["anomaly_threshold" if track == "nn" else "std_multiplier"])
    assert out["status"] == "FAIL" and out["coords"] == "v3"
    assert any(_overlaps(b, DEFECT) for b in out["boxes"]), out["boxes"]
    assert out["heatmap_vis"].shape == img.shape and out["pred_mask"].shape == img.shape[:2]
    assert set(out["timings_ms"]) == {"reference", "inference", "ood", "render", "total"}


def test_centred_object_box_is_mapped_back_through_the_shift(tmp_path):
    """Train objects sit in the centre, the test object is shifted: the v3 box must follow the
    defect in the original image; v2 (the published benchmark coordinates) keeps the shift."""
    rng = np.random.default_rng(1)
    cfg = _cfg(tmp_path, "cv", "centroid", [_object(rng, (80, 80)) for _ in range(8)])
    insp = Inspector(cfg)
    defect = (98, 92, 14, 14)
    img = _with_defect(_object(rng, (105, 100)), defect)
    v3 = insp.inspect(img, coords="v3")
    v2 = insp.inspect(img, coords="v2")
    assert v3["status"] == v2["status"] == "FAIL"
    assert any(_overlaps(b, defect) for b in v3["boxes"]), v3["boxes"]
    assert not any(_overlaps(b, defect) for b in v2["boxes"]), v2["boxes"]


def test_threshold_override_changes_the_decision_not_the_ood_rule(tmp_path):
    rng = np.random.default_rng(2)
    cfg = _cfg(tmp_path, "cv", "none", [_texture(rng) for _ in range(8)])
    insp = Inspector(cfg)
    img = _with_defect(_texture(rng))
    strict, lax = inspect_for_hmi(img, insp, 3.0), inspect_for_hmi(img, insp, 1e6)
    assert strict["status"] == "FAIL" and lax["status"] == "PASS"
    assert strict["defect_ratio"] == lax["defect_ratio"]


def test_out_of_distribution_image_is_invalid_without_boxes(tmp_path):
    rng = np.random.default_rng(3)
    cfg = _cfg(tmp_path, "cv", "none", [_texture(rng) for _ in range(8)])
    out = inspect_for_hmi(np.zeros((128, 128, 3), np.uint8), Inspector(cfg), 3.0)
    assert out["status"] == "INVALID" and out["boxes"] == [] and not out["pred_mask"].any()


def test_latency_measurement_on_synthetic_config(tmp_path):
    rng = np.random.default_rng(4)
    cfg = _cfg(tmp_path, "cv", "none", [_texture(rng) for _ in range(8)])
    for i in range(5):
        cv2.imwrite(str(tmp_path / "test" / "bad" / f"{i:03d}.png"), _with_defect(_texture(rng)))
    path = tmp_path / "cfg_cv.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert sample_test_images(tmp_path / "test", 3) == sample_test_images(tmp_path / "test", 3)
    assert len(sample_test_images(tmp_path / "test", 0)) == 5
    summary, rows = measure_config(str(path), 3, None)
    assert summary["n_images"] == len(rows) == 3
    assert summary["cache_built"] is True and summary["reference_ms"] > 0
    assert all(r["e2e_ms"] >= r["inference_ms"] for r in rows)
    summary2, _ = measure_config(str(path), 3, None)
    assert summary2["cache_built"] is False  # second run reuses the cache
