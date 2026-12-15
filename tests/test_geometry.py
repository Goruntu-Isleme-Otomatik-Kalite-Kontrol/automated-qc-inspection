"""v2.1 geometry: rotation alignment, strip crop, and the inverse mapping back to the original image."""
import cv2
import numpy as np
import pytest

from src.geometry import boxes_to_original, map_points_to_processed, warp_to_original
from src.nn_detector import postprocess_heatmap, save_memory_bank
from src.pipeline import nn_bank_cache_is_valid, nn_bank_signature
from src.preprocessing import preprocess_image, preprocess_with_transform

SIZE = 512
STRIP = dict(align_rotation=True, strip_half_height_ratio=0.21875, target_size=(224, 96))
MARKER_BGR = (0, 0, 255)


def _screw_like(angle_deg: float, center=(230, 280), length=300, marker_t=0.65):
    """Dark shaft with a heavier round head on a light background, plus a red marker on the shaft.

    Returns the image and the marker centre (x, y) in original coordinates.
    """
    img = np.full((SIZE, SIZE, 3), 200, dtype=np.uint8)
    a = np.radians(angle_deg)
    d = np.array([np.cos(a), np.sin(a)])
    c = np.array(center, dtype=float)
    head, tip = c - d * length / 2, c + d * length / 2
    cv2.line(img, tuple(np.round(head).astype(int)), tuple(np.round(tip).astype(int)), (40, 40, 40), 22)
    cv2.circle(img, tuple(np.round(head).astype(int)), 34, (40, 40, 40), -1)
    marker = head + d * length * marker_t
    m = np.round(marker).astype(int)
    cv2.rectangle(img, tuple(m - 5), tuple(m + 5), MARKER_BGR, -1)
    return img, marker


def _silhouette(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return mask


def test_flags_off_is_v2_and_transform_is_centroid_shift():
    img, _ = _screw_like(30)
    out_a = preprocess_image(img, color_space="rgb", target_size=(224, 224))
    out_b, transform = preprocess_with_transform(img, color_space="rgb", target_size=(224, 224))
    assert np.array_equal(out_a, out_b)
    # v2 transform: pure translation + scale, no rotation
    assert transform[0, 1] == 0 and transform[1, 0] == 0
    assert transform[0, 0] == pytest.approx(224 / SIZE) and transform[1, 1] == pytest.approx(224 / SIZE)


@pytest.mark.parametrize("angle", [-150, -60, 0, 35, 90, 170])
def test_rotation_puts_major_axis_horizontal_and_head_left(angle):
    img, _ = _screw_like(angle)
    aligned, _ = preprocess_with_transform(img, color_space="rgb", align_rotation=True)
    m = cv2.moments(_silhouette(aligned))
    orientation = 0.5 * np.degrees(np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    assert abs(orientation) < 2.0
    assert m["mu20"] > m["mu02"]
    assert abs(m["m10"] / m["m00"] - SIZE / 2) < 3 and abs(m["m01"] / m["m00"] - SIZE / 2) < 3
    sil = _silhouette(aligned) > 0
    assert sil[:, : SIZE // 2].sum() > sil[:, SIZE // 2:].sum()  # heavier head on the left


@pytest.mark.parametrize("angle", [-150, -60, 0, 35, 90, 170])
def test_forward_transform_lands_on_marker(angle):
    img, marker = _screw_like(angle)
    proc, transform = preprocess_with_transform(img, color_space="rgb", **STRIP)
    px, py = map_points_to_processed(marker, transform)[0]
    patch = proc[int(round(py)) - 1: int(round(py)) + 2, int(round(px)) - 1: int(round(px)) + 2].astype(int)
    red = patch[..., 0] - np.maximum(patch[..., 1], patch[..., 2])  # processed image is RGB
    assert red.max() > 100


@pytest.mark.parametrize("angle", [-150, -60, 0, 35, 90, 170])
def test_mask_and_heatmap_round_trip_to_original(angle):
    img, marker = _screw_like(angle)
    proc, transform = preprocess_with_transform(img, color_space="rgb", **STRIP)
    # Mark the marker region in processed space and bring it back to the original image
    red = (proc[..., 0].astype(int) - np.maximum(proc[..., 1], proc[..., 2]) > 100).astype(np.uint8) * 255
    back = warp_to_original(red, transform, (SIZE, SIZE), cv2.INTER_NEAREST)
    truth = np.zeros((SIZE, SIZE), np.uint8)
    m = np.round(marker).astype(int)
    cv2.rectangle(truth, tuple(m - 5), tuple(m + 5), 255, -1)
    inter = np.logical_and(back > 0, truth > 0).sum()
    union = np.logical_or(back > 0, truth > 0).sum()
    assert inter / union > 0.6
    heat = warp_to_original(red.astype(np.float32) / 255.0, transform, (SIZE, SIZE), cv2.INTER_LINEAR)
    assert heat[m[1], m[0]] > 0.5 and heat.shape == (SIZE, SIZE)


@pytest.mark.parametrize("angle", [-150, -60, 0, 35, 90, 170])
def test_boxes_to_original_cover_the_back_projected_region(angle):
    img, marker = _screw_like(angle)
    _, transform = preprocess_with_transform(img, color_space="rgb", **STRIP)
    px, py = map_points_to_processed(marker, transform)[0]
    mask = np.zeros((96, 224), np.uint8)
    cv2.rectangle(mask, (int(px) - 8, int(py) - 6), (int(px) + 8, int(py) + 6), 255, -1)
    boxes = boxes_to_original(mask, transform, (SIZE, SIZE), min_defect_area_px=20)
    assert len(boxes) == 1
    x, y, w, h = boxes[0]
    assert x <= marker[0] <= x + w and y <= marker[1] <= y + h
    ys, xs = np.nonzero(warp_to_original(mask, transform, (SIZE, SIZE), cv2.INTER_NEAREST))
    assert xs.min() >= x and xs.max() < x + w and ys.min() >= y and ys.max() < y + h


def test_box_count_matches_decision_rule():
    rng = np.random.default_rng(0)
    heat = cv2.GaussianBlur(rng.random((96, 224)).astype(np.float32), (0, 0), 4) * 2.0
    img, _ = _screw_like(20)
    _, transform = preprocess_with_transform(img, color_space="rgb", **STRIP)
    for thr in np.linspace(heat.min(), heat.max(), 12):
        boxes, cleaned = postprocess_heatmap(heat, float(thr), min_defect_area_px=30)
        assert len(boxes_to_original(cleaned, transform, (SIZE, SIZE), 30)) == len(boxes)


def test_invalid_flag_combinations():
    img, _ = _screw_like(0)
    with pytest.raises(ValueError):
        preprocess_with_transform(img, color_space="rgb", strip_half_height_ratio=0.2)
    with pytest.raises(ValueError):
        preprocess_with_transform(img, color_space="lab", align_rotation=True)


def test_stale_or_foreign_cache_is_rejected(tmp_path):
    aligned = {"blur_kernel_size": 9, "bg_mode": "auto", "use_clahe": False, "target_size": [448, 192],
               "align_rotation": True, "strip_half_height_ratio": 0.21875}
    model = {"max_patches": 15000, "bank_seed": 42}
    bank = np.zeros((4, 384), np.float32)

    good = tmp_path / "good.npz"
    save_memory_bank(good, bank, metadata=nn_bank_signature(aligned, model))
    assert nn_bank_cache_is_valid(good, aligned, model)
    assert not nn_bank_cache_is_valid(good, {**aligned, "target_size": [224, 224]}, model)
    assert not nn_bank_cache_is_valid(good, aligned, {**model, "bank_seed": 1})

    legacy = tmp_path / "legacy.npz"  # v2 bank without metadata
    save_memory_bank(legacy, bank)
    assert not nn_bank_cache_is_valid(legacy, aligned, model)
    v2 = {"blur_kernel_size": 9, "bg_mode": "auto", "use_clahe": False, "target_size": [224, 224]}
    assert nn_bank_cache_is_valid(legacy, v2, model)  # v2 configs keep their behaviour
    assert not nn_bank_cache_is_valid(tmp_path / "missing.npz", v2, model)
