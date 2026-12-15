"""Hybrid-track calibration using defect-free training images only (no test images).

The training images (train/good) are split into a fit part, used to build a temporary
memory bank, and a held-out part. The anomaly threshold is the smallest grid value at
which at most `fp_budget` of the held-out good images would be flagged FAIL; the HMI's
out-of-distribution (INVALID) limits are derived from the same held-out images.

    python -m src.calibrate --config configs/screw_nn.yaml [--bank-seed 42]

Writes a JSON report (results/calibration/<config>_seed<bank_seed>.json) with every
parameter, seed and intermediate count, so the configured values can be reproduced.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.acquisition import load_images
from src.nn_detector import (
    ResNetPatchFeatureExtractor,
    build_memory_bank,
    detect_nn_defects,
    postprocess_heatmap,
)
from src.pipeline import nn_preprocess_kwargs, prepare_nn_input, uses_geometric_alignment
from src.preprocessing import _segment_silhouette, preprocess_with_transform

DEFAULT_CALIBRATION = {
    "split_seed": 42,
    "val_fraction": 0.2,
    "fp_budget": 0.05,
    "threshold_grid": [0.30, 1.30, 0.01],  # start, stop (exclusive), step
}
# Out-of-distribution limits used by the HMI; never tighter than these v2 defaults
DEFAULT_OOD_NN = {
    "max_area_ratio": 0.45,
    "max_mean_score": 0.52,
    "max_p90_score": 0.78,
    "max_peak_score": 0.98,
    "min_fg_ratio": 0.10,
    "max_fg_ratio": 0.80,
}
OOD_MARGIN = 1.2


def foreground_ratio(rgb: np.ndarray) -> float:
    """Otsu foreground share of a processed image (same rule as the HMI's OOD check)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean([mask[0, 0], mask[0, -1], mask[-1, 0], mask[-1, -1]]) > 127:
        mask = cv2.bitwise_not(mask)
    return float(np.mean(mask > 0))


def split_train(n_images: int, split_seed: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (fit, held-out) index split of the training images."""
    perm = np.random.default_rng(split_seed).permutation(n_images)
    n_val = max(1, int(round(val_fraction * n_images)))
    return perm[n_val:], perm[:n_val]


def estimate_strip_half_height_ratio(images: list[np.ndarray], prep_cfg: dict) -> dict:
    """Strip height from training images: p99 of the aligned silhouette's vertical half
    extent x 1.3, rounded up to a multiple of 16 px, as a fraction of the image height."""
    kw = nn_preprocess_kwargs(prep_cfg)
    extents, heights = [], []
    for img in images:
        aligned, _ = preprocess_with_transform(
            img, kernel_size=kw["kernel_size"], bg_threshold=kw["bg_threshold"], color_space="rgb",
            bg_mode=kw["bg_mode"], use_clahe=False, target_size=None, align_rotation=True,
        )
        gray = cv2.GaussianBlur(cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY), (kw["kernel_size"],) * 2, 0)
        ys, _ = np.nonzero(_segment_silhouette(gray, kw["bg_mode"], kw["bg_threshold"]))
        h = aligned.shape[0]
        extents.append(float(np.abs(ys - h / 2).max()))
        heights.append(h)
    p99 = float(np.percentile(extents, 99))
    half_h = int(np.ceil(p99 * 1.3 / 16) * 16)
    return {
        "p99_half_extent_px": round(p99, 2),
        "half_height_px": half_h,
        "image_height_px": int(np.median(heights)),
        "strip_half_height_ratio": half_h / float(np.median(heights)),
    }


def calibrate_nn(
    cfg: dict,
    bank_seed: int | None = None,
    extractor: ResNetPatchFeatureExtractor | None = None,
    estimate_strip: bool = False,
) -> dict:
    """Run the calibration for a hybrid-track config and return the full report."""
    prep_cfg = cfg["preprocessing"]
    insp_cfg = cfg["inspection"]
    model_cfg = cfg.get("model", {})
    cal = {**DEFAULT_CALIBRATION, **(cfg.get("calibration") or {})}
    bank_seed = int(model_cfg.get("bank_seed", 42) if bank_seed is None else bank_seed)
    max_patches = int(model_cfg.get("max_patches", 15000))
    min_area = insp_cfg.get("min_defect_area_px", 120)
    morph = insp_cfg.get("morph_kernel_size", 5)
    extractor = extractor or ResNetPatchFeatureExtractor(device=model_cfg.get("device"))

    raw = [img for _, img in load_images(cfg["paths"]["reference_dir"])]
    if not raw:
        raise FileNotFoundError(f"No training images in {cfg['paths']['reference_dir']}")
    processed = [prepare_nn_input(img, prep_cfg)[0] for img in raw]

    fit_idx, val_idx = split_train(len(processed), cal["split_seed"], cal["val_fraction"])
    bank = build_memory_bank(
        [processed[i] for i in fit_idx], extractor=extractor, max_patches=max_patches, seed=bank_seed
    )
    heatmaps = [
        detect_nn_defects(processed[i], bank, extractor, anomaly_threshold=np.inf)["heatmap"]
        for i in val_idx
    ]

    start, stop, step = cal["threshold_grid"]
    grid = np.round(np.arange(start, stop, step), 2)
    budget = max(1, int(np.floor(cal["fp_budget"] * len(val_idx))))
    fails = {
        float(t): sum(len(postprocess_heatmap(h, t, min_area, morph)[0]) > 0 for h in heatmaps)
        for t in grid
    }
    threshold = next((t for t, n in fails.items() if n <= budget), None)
    if threshold is None:
        raise RuntimeError("No threshold in the grid meets the false-alarm budget")

    stats = []
    for h, i in zip(heatmaps, val_idx):
        stats.append({
            "max_area_ratio": float(np.mean(h > threshold * 0.85)),
            "max_mean_score": float(np.mean(h)),
            "max_p90_score": float(np.percentile(h, 90)),
            "max_peak_score": float(np.max(h)),
            "fg_ratio": foreground_ratio(processed[i]),
        })
    worst = {k: max(s[k] for s in stats) for k in DEFAULT_OOD_NN if k.startswith("max_") and k != "max_fg_ratio"}
    fg_min = min(s["fg_ratio"] for s in stats)
    fg_max = max(s["fg_ratio"] for s in stats)
    ood = {k: round(max(DEFAULT_OOD_NN[k], OOD_MARGIN * v), 2) for k, v in worst.items()}
    ood["min_fg_ratio"] = round(min(DEFAULT_OOD_NN["min_fg_ratio"], 0.8 * fg_min), 2)
    ood["max_fg_ratio"] = round(max(DEFAULT_OOD_NN["max_fg_ratio"], min(0.95, OOD_MARGIN * fg_max)), 2)

    report = {
        "config_paths": cfg["paths"],
        "preprocessing": {**nn_preprocess_kwargs(prep_cfg), "target_size": list(nn_preprocess_kwargs(prep_cfg)["target_size"])},
        "geometric_alignment": uses_geometric_alignment(prep_cfg),
        "calibration": cal,
        "bank_seed": bank_seed,
        "max_patches": max_patches,
        "min_defect_area_px": min_area,
        "morph_kernel_size": morph,
        "n_train": len(processed),
        "n_fit": int(len(fit_idx)),
        "n_heldout": int(len(val_idx)),
        "fp_budget_images": budget,
        "heldout_fail_count_by_threshold": {f"{t:.2f}": n for t, n in fails.items()},
        "anomaly_threshold": threshold,
        "heldout_worst": {**{k: round(v, 4) for k, v in worst.items()}, "min_fg_ratio": round(fg_min, 4), "max_fg_ratio": round(fg_max, 4)},
        "ood": ood,
    }
    if estimate_strip:
        report["strip_estimate"] = estimate_strip_half_height_ratio(raw, prep_cfg)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate a hybrid-track config on train/good only")
    parser.add_argument("--config", required=True)
    parser.add_argument("--bank-seed", type=int, default=None, help="Memory-bank sampling seed (default: config)")
    parser.add_argument("--estimate-strip", action="store_true", help="Also derive strip_half_height_ratio")
    parser.add_argument("--out", default=None, help="JSON report path")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    report = calibrate_nn(cfg, bank_seed=args.bank_seed, estimate_strip=args.estimate_strip)
    report["config"] = args.config

    out = Path(args.out or f"results/calibration/{Path(args.config).stem}_seed{report['bank_seed']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"anomaly_threshold: {report['anomaly_threshold']}  (held-out good: {report['n_heldout']}, "
          f"budget {report['fp_budget_images']} image(s))")
    print(f"ood: {report['ood']}")
    if "strip_estimate" in report:
        print(f"strip: {report['strip_estimate']}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
