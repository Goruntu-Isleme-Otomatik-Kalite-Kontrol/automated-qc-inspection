"""QC-003: benchmark metrics, INVALID accounting, threshold-free scores."""
import cv2
import numpy as np
import pytest

from src.benchmark import auroc, summarize
from src.inspection import defect_score, detect_defects


def _rec(defect, status, hmi=None, score=0.0, iou=None):
    return {"defect": defect, "status": status, "hmi_status": hmi or status, "score": score, "iou": iou,
            "dice": iou, "latency_ms": 10.0, "e2e_ms": 12.0}


def test_auroc_threshold_free():
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5
    assert auroc([0.3, 0.4], [1, 1]) is None  # one class only


def test_invalid_is_never_counted_as_pass():
    recs = [
        _rec(True, "FAIL"),                    # TP in both views
        _rec(True, "FAIL", hmi="INVALID"),     # decision TP, strict FN
        _rec(False, "PASS"),                   # TN
        _rec(False, "PASS", hmi="INVALID"),    # decision TN, strict FP
    ]
    m = summarize(recs)
    assert (m["tp"], m["tn"], m["fp"], m["fn"]) == (2, 2, 0, 0)
    assert m["f1_pct"] == 100.0
    assert m["invalid_good"] == 1 and m["invalid_defect"] == 1 and m["coverage_pct"] == 50.0
    # strict: TP 1, FN 1, FP 1 -> precision 0.5, recall 0.5, F1 0.5
    assert m["strict_precision_pct"] == 50.0 and m["strict_recall_pct"] == 50.0 and m["strict_f1_pct"] == 50.0


def test_iou_only_over_defective_images_and_latency_stats():
    recs = [_rec(True, "FAIL", iou=0.4), _rec(True, "PASS", iou=0.0), _rec(False, "PASS", iou=0.9)]
    m = summarize(recs)
    assert m["mean_iou_pct"] == 20.0
    assert m["latency_ms_mean"] == 10.0 and m["e2e_ms_mean"] == 12.0 and m["fps"] == 100.0


@pytest.mark.parametrize("seed", range(5))
def test_defect_score_is_the_largest_std_multiplier_that_still_detects(seed):
    rng = np.random.default_rng(seed)
    mean = rng.uniform(80, 160, (60, 60, 3)).astype(np.float32)
    std = rng.uniform(2, 10, (60, 60, 3)).astype(np.float32)
    img = np.clip(mean + rng.normal(0, 1, mean.shape) * std, 0, 255)
    img[20:32, 25:40] += rng.uniform(40, 90)  # a defect large enough to survive the opening
    img = np.clip(img, 0, 255).astype(np.uint8)
    score = defect_score(img, mean, std, min_abs_diff=10)
    for k in np.linspace(0.5, score + 3, 25):
        if abs(k - score) < 1e-3:
            continue
        diff = np.abs(img.astype(np.float32) - mean)
        exceeded = np.any(diff > k * std + 10, axis=2).astype(np.uint8) * 255
        opened = cv2.morphologyEx(exceeded, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        assert bool(opened.any()) == (score > k)
    found, _ = detect_defects(img, mean, std, std_multiplier=max(score - 0.5, 0.1), min_abs_diff=10, min_defect_area_px=1)
    assert found
