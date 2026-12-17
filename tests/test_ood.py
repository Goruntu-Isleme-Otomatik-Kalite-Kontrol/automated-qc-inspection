"""QC-003: central OOD/INVALID rules (src.ood)."""
import numpy as np

from src.ood import (
    DEFAULT_OOD_CV, DEFAULT_OOD_NN, compute_nn_ood, cv_is_ood, cv_ood_stats, foreground_ratio,
    nn_is_ood, nn_ood_stats, ood_limits,
)


def _object_rgb():
    img = np.full((64, 64, 3), 230, np.uint8)
    img[16:48, 16:48] = 40  # 25% dark foreground
    return img


def test_defaults_match_the_published_v2_values():
    assert DEFAULT_OOD_NN == {"max_area_ratio": 0.45, "max_mean_score": 0.52, "max_p90_score": 0.78,
                              "max_peak_score": 0.98, "min_fg_ratio": 0.10, "max_fg_ratio": 0.80}
    assert DEFAULT_OOD_CV == {"max_area_ratio": 0.35, "max_mean_diff": 28.0, "max_aspect_diff": 0.25}


def test_config_overrides_single_limits():
    limits = ood_limits({"ood": {"max_mean_score": 0.65}}, DEFAULT_OOD_NN)
    assert limits["max_mean_score"] == 0.65 and limits["max_p90_score"] == 0.78
    assert ood_limits({}, DEFAULT_OOD_CV) == DEFAULT_OOD_CV


def test_foreground_ratio():
    assert abs(foreground_ratio(_object_rgb()) - 0.25) < 1e-6


def test_nn_rule_normal_vs_foreign():
    proc = _object_rgb()
    normal = np.full((64, 64), 0.2, np.float32)
    ok, _ = compute_nn_ood(normal, proc, 0.3, 0.5, {})
    assert not ok
    foreign = np.full((64, 64), 0.9, np.float32)  # everything anomalous: a different product
    bad, area = compute_nn_ood(foreign, proc, 0.9, 0.5, {})
    assert bad and area == 1.0
    stats = nn_ood_stats(normal, proc, 0.3, 0.5)
    assert nn_is_ood(stats, {**DEFAULT_OOD_NN, "max_fg_ratio": 0.2})  # fg 0.25 above a tight limit
    # texture configs disable the foreground check with limits 0..1
    assert not nn_is_ood({**stats, "fg_ratio": 0.97}, {**DEFAULT_OOD_NN, "min_fg_ratio": 0.0, "max_fg_ratio": 1.0})


def test_cv_rule():
    mean = np.full((32, 32, 3), 100, np.float32)
    same = cv_ood_stats(mean.astype(np.uint8), mean, (32, 32), (32, 32))
    assert not cv_is_ood(same, DEFAULT_OOD_CV)
    far = cv_ood_stats(np.full((32, 32, 3), 200, np.uint8), mean, (32, 32), (32, 32))
    assert far["mean_diff"] == 100 and cv_is_ood(far, DEFAULT_OOD_CV)
    wide = cv_ood_stats(mean.astype(np.uint8), mean, (64, 32), (32, 32))  # aspect 2.0 vs 1.0
    assert cv_is_ood(wide, DEFAULT_OOD_CV)
