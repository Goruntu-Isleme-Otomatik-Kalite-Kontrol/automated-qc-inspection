"""Streamlit-free part of the HMI: the per-image inspection with separate timings and the
visualisations (heatmap overlay, boxes, status label). Used by app.py and by the latency
measurement (python -m src.hmi_latency), so both time exactly the same code."""
import time

import cv2
import numpy as np

from src.pipeline import Inspector

# Threshold slider ranges (anomaly_threshold, std_multiplier); every calibrated config value
# must lie inside them (tests/test_hmi.py)
NN_SLIDER = (0.30, 1.00)
CV_SLIDER = (1.5, 15.0)


def overlay_heatmap(bgr_img: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Anomali ısı haritasını orijinal görüntü üzerine renkli olarak bindirir."""
    h, w = bgr_img.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
    hm_norm = np.clip(hm_resized / 1.2, 0.0, 1.0)
    hm_uint8 = (hm_norm * 255).astype(np.uint8)
    colored_hm = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    return cv2.addWeighted(bgr_img, 1.0 - alpha, colored_hm, alpha, 0)


def draw_inspection_boxes(
    bgr_img: np.ndarray, boxes: list[tuple[int, int, int, int]], status: str
) -> np.ndarray:
    """Tespit edilen kusur kutularını ve görüntü boyutuna ölçekli durum etiketini çizer."""
    annotated = bgr_img.copy()
    h, w = annotated.shape[:2]

    if status == "FAIL":
        color = (0, 0, 255)
    elif status == "INVALID":
        color = (0, 165, 255)
    else:
        color = (0, 200, 0)

    box_thick = max(2, int(round(w / 320.0)))
    for x, y, bw, bh in boxes:
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, box_thick)

    label = f"STATUS: {status} ({len(boxes)})"
    font_scale = max(0.45, min(1.05, w / 820.0))
    text_thick = max(1, int(round(font_scale * 2.2)))
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thick)

    pad = max(6, int(round(w * 0.015)))
    cv2.rectangle(annotated, (pad, pad), (pad + tw + 12, pad + th + baseline + 10), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        label,
        (pad + 6, pad + th + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        text_thick,
        cv2.LINE_AA,
    )
    return annotated


def inspect_for_hmi(
    bgr_img: np.ndarray, inspector: Inspector, threshold: float, heatmap_alpha: float = 0.45
) -> dict:
    """Inspect one image exactly as the benchmark does (coords v3) and draw the HMI views.

    The HMI decision is `hmi_status`: INVALID when the out-of-distribution rule rejects the
    image (then no boxes or mask are shown), otherwise PASS/FAIL at the given threshold.
    timings_ms: inference (preprocessing, model, back-projection), ood, render, total
    (the caller adds the reference / cache time).
    """
    t0 = time.perf_counter()
    orig_h, orig_w = bgr_img.shape[:2]
    res = inspector.inspect(bgr_img, coords="v3", threshold=threshold, with_ood=True, with_maps=True,
                            with_score=False)
    status = res["hmi_status"]

    t_render = time.perf_counter()
    if status == "INVALID":
        boxes = []
        pred_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    else:
        boxes = res["boxes"]
        pred_mask = res["binary_mask"]
    heatmap_vis = overlay_heatmap(bgr_img, res["heatmap"], alpha=heatmap_alpha)
    result_vis = draw_inspection_boxes(bgr_img, boxes, status)
    render_ms = (time.perf_counter() - t_render) * 1000.0

    return {
        "status": status,
        "boxes": boxes,
        "pred_mask": pred_mask,
        "max_score": float(res["max_score"] if inspector.is_nn else res["max_diff"]),
        "defect_ratio": res["ood"]["area_ratio"],
        "heatmap_vis": heatmap_vis,
        "result_vis": result_vis,
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
        "timings_ms": {
            "reference": 0.0,
            "inference": res["latency_ms"],
            "ood": res["ood_ms"],
            "render": render_ms,
            "total": (time.perf_counter() - t0) * 1000.0,
        },
        "coords": res["coords"],
        "threshold": float(threshold),
    }
