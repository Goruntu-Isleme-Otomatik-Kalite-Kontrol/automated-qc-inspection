"""Out-of-distribution (INVALID) rules shared by the Streamlit HMI, the pipeline and calibration.

An image is INVALID when it does not look like the trained product at all (wrong object,
empty frame, wrong framing). The rules and their default limits used to live in app.py;
they are kept here unchanged so every caller applies exactly the same decision.
A config's optional `ood:` section overrides individual limits.
"""
import cv2
import numpy as np

# Hybrid (ResNet-18) track. Texture configs disable the foreground check by setting
# min_fg_ratio: 0.0 and max_fg_ratio: 1.0, because a texture has no foreground/background.
DEFAULT_OOD_NN = {
    "max_area_ratio": 0.45,
    "max_mean_score": 0.52,
    "max_p90_score": 0.78,
    "max_peak_score": 0.98,
    "min_fg_ratio": 0.10,
    "max_fg_ratio": 0.80,
}
# Classical CV (CIE LAB statistical) track
DEFAULT_OOD_CV = {
    "max_area_ratio": 0.35,
    "max_mean_diff": 28.0,
    "max_aspect_diff": 0.25,
}
# A pixel counts towards the CV "foreign area" when its mean LAB deviation exceeds this
CV_FOREIGN_DIFF = 35.0
# NN "foreign area" = share of heatmap above this fraction of the configured threshold
NN_AREA_FRACTION = 0.85


def ood_limits(cfg: dict, defaults: dict) -> dict:
    """Default limits merged with the config's optional `ood:` section."""
    return {**defaults, **(cfg.get("ood") or {})}


def foreground_ratio(rgb: np.ndarray) -> float:
    """Otsu foreground share of a processed RGB image (corners decide which side is background)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean([mask[0, 0], mask[0, -1], mask[-1, 0], mask[-1, -1]]) > 127:
        mask = cv2.bitwise_not(mask)
    return float(np.mean(mask > 0))


def nn_ood_stats(heatmap: np.ndarray, proc_img: np.ndarray, max_score: float, base_thresh: float) -> dict:
    """Statistics the hybrid-track OOD rule looks at, all in processed-image space."""
    return {
        "area_ratio": float(np.mean(heatmap > (base_thresh * NN_AREA_FRACTION))),
        "mean_score": float(np.mean(heatmap)),
        "p90_score": float(np.percentile(heatmap, 90)),
        "peak_score": float(max_score),
        "fg_ratio": foreground_ratio(proc_img),
    }


def nn_is_ood(stats: dict, limits: dict) -> bool:
    return (
        stats["area_ratio"] > limits["max_area_ratio"]
        or stats["mean_score"] > limits["max_mean_score"]
        or stats["p90_score"] > limits["max_p90_score"]
        or stats["peak_score"] > limits["max_peak_score"]
        or stats["fg_ratio"] < limits["min_fg_ratio"]
        or stats["fg_ratio"] > limits["max_fg_ratio"]
    )


def compute_nn_ood(
    heatmap: np.ndarray, proc_img: np.ndarray, max_score: float, base_thresh: float, cfg: dict
) -> tuple[bool, float]:
    """(is_ood, foreign-area ratio) for the hybrid track; base_thresh = the config's anomaly_threshold."""
    stats = nn_ood_stats(heatmap, proc_img, max_score, base_thresh)
    return nn_is_ood(stats, ood_limits(cfg, DEFAULT_OOD_NN)), stats["area_ratio"]


def cv_diff_map(proc_img: np.ndarray, mean_img: np.ndarray) -> np.ndarray:
    """Mean absolute LAB deviation from the reference mean, per pixel."""
    return np.mean(np.abs(proc_img.astype(np.float32) - mean_img.astype(np.float32)), axis=-1)


def cv_ood_stats_from_diff(diff_map: np.ndarray, orig_wh: tuple[int, int], ref_wh: tuple[int, int]) -> dict:
    return {
        "mean_diff": float(np.mean(diff_map)),
        "area_ratio": float(np.mean(diff_map > CV_FOREIGN_DIFF)),
        "aspect_diff": abs((orig_wh[0] / orig_wh[1]) - (ref_wh[0] / ref_wh[1])),
    }


def cv_ood_stats(
    proc_img: np.ndarray, mean_img: np.ndarray, orig_wh: tuple[int, int], ref_wh: tuple[int, int]
) -> dict:
    """Statistics the classical-track OOD rule looks at (proc_img at the reference resolution)."""
    return cv_ood_stats_from_diff(cv_diff_map(proc_img, mean_img), orig_wh, ref_wh)


def cv_is_ood(stats: dict, limits: dict) -> bool:
    return (
        stats["area_ratio"] > limits["max_area_ratio"]
        or stats["mean_diff"] > limits["max_mean_diff"]
        or stats["aspect_diff"] > limits["max_aspect_diff"]
    )
