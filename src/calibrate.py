"""Calibration of both tracks on defect-free training images only (no test images).

The training images (train/good, sorted file order) are split deterministically into a fit
part (80%) and a held-out part (20%). Thresholds are chosen on the held-out good images:

  hybrid (NN)    smallest anomaly_threshold in the grid at which at most fp_budget of the
                 held-out images would be flagged FAIL (memory bank from the fit part).
  classical (CV) first (min_abs_diff, std_multiplier) pair, smaller min_abs_diff first, then
                 smaller std_multiplier, with at most fp_budget held-out FAILs (mean/std from
                 the fit part).

The false-alarm budget is floor(fp_budget * held-out count); no minimum of one image is
granted. When no grid value meets the budget, the report says so and gives no values.
The HMI's out-of-distribution (INVALID) limits come from the same held-out images: 1.2x the
worst held-out value, never tighter than the v2 defaults; texture categories disable the
foreground check (a texture has no foreground).

A second, 100% reference (fit + held-out) is evaluated on the held-out images as a diagnostic
only: those images are inside that reference, so it is not an independent validation.

    python -m src.calibrate --config configs/screw_nn.yaml
    python -m src.calibrate --categories carpet tile --tracks cv nn --out-dir results/calibration/<run>

Reports are never overwritten.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.acquisition import load_images
from src.inspection import detect_defects
from src.nn_detector import (
    ResNetPatchFeatureExtractor,
    build_memory_bank,
    detect_nn_defects,
    postprocess_heatmap,
)
from src.ood import DEFAULT_OOD_CV, DEFAULT_OOD_NN, cv_ood_stats, nn_ood_stats
from src.pipeline import (
    accumulate_mean_std,
    cv_preprocess_kwargs,
    nn_preprocess_kwargs,
    prepare_nn_input,
    uses_geometric_alignment,
)
from src.preprocessing import _segment_silhouette, preprocess_image, preprocess_with_transform

DEFAULT_CALIBRATION = {
    "split_seed": 42,
    "val_fraction": 0.2,
    "fp_budget": 0.05,
    "threshold_grid": [0.30, 1.30, 0.01],  # NN: start, stop (exclusive), step
    "min_abs_diff_grid": [22, 30, 40],  # CV
    "std_multiplier_grid": [2.5, 2.8, 3.1, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0],  # CV
}
# Out-of-distribution limits: never tighter than the v2 defaults in src.ood
OOD_MARGIN = 1.2
DIAGNOSTIC_NOTE = (
    "Diagnostic only: the held-out images are part of this 100% reference, so these numbers "
    "are not an independent validation."
)


def split_train(n_images: int, split_seed: int, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic (fit, held-out) index split of the training images."""
    perm = np.random.default_rng(split_seed).permutation(n_images)
    n_val = max(1, int(round(val_fraction * n_images)))
    return perm[n_val:], perm[:n_val]


def false_alarm_budget(fp_budget: float, n_heldout: int) -> int:
    """Allowed held-out FAILs: floor(fp_budget * n); small held-out sets get zero."""
    return int(np.floor(fp_budget * n_heldout + 1e-9))


def subset_fingerprint(folder: str | Path, names: list[str]) -> str:
    """SHA-256 over the subset's file names and contents, in the given order."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256((Path(folder) / name).read_bytes()).digest())
    return digest.hexdigest()


def _split_report(folder: str, names: list[str], fit_idx, val_idx, cal: dict) -> dict:
    fit_names = [names[i] for i in fit_idx]
    val_names = [names[i] for i in val_idx]
    return {
        "reference_dir": folder,
        "split_seed": cal["split_seed"],
        "val_fraction": cal["val_fraction"],
        "n_train": len(names),
        "n_fit": len(fit_names),
        "n_heldout": len(val_names),
        "fit_files": fit_names,
        "heldout_files": val_names,
        "fit_sha256": subset_fingerprint(folder, fit_names),
        "heldout_sha256": subset_fingerprint(folder, val_names),
        "all_sha256": subset_fingerprint(folder, sorted(names)),
    }


def _quantiles(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {q: round(float(np.percentile(v, p)), 4) for q, p in (("min", 0), ("p50", 50), ("p95", 95), ("max", 100))}


def category_kind(config_path: str | Path) -> str:
    """'texture' or 'object' from configs/categories.yaml (configs/<name>_<track>.yaml)."""
    from src.registry import categories

    name = Path(config_path).stem.rsplit("_", 1)[0]
    for c in categories():
        if c.name == name:
            return c.kind
    return "object"


def _round_limit(value: float, digits: int) -> float:
    return float(np.round(value, digits))


def nn_ood_limits(stats: list[dict], kind: str) -> tuple[dict, dict]:
    """(limits, worst held-out values) for the hybrid track."""
    worst = {
        "max_area_ratio": max(s["area_ratio"] for s in stats),
        "max_mean_score": max(s["mean_score"] for s in stats),
        "max_p90_score": max(s["p90_score"] for s in stats),
        "max_peak_score": max(s["peak_score"] for s in stats),
        "min_fg_ratio": min(s["fg_ratio"] for s in stats),
        "max_fg_ratio": max(s["fg_ratio"] for s in stats),
    }
    limits = {k: _round_limit(max(DEFAULT_OOD_NN[k], OOD_MARGIN * worst[k]), 2)
              for k in ("max_area_ratio", "max_mean_score", "max_p90_score", "max_peak_score")}
    if kind == "texture":
        limits["min_fg_ratio"], limits["max_fg_ratio"] = 0.0, 1.0
    else:
        limits["min_fg_ratio"] = _round_limit(min(DEFAULT_OOD_NN["min_fg_ratio"], 0.8 * worst["min_fg_ratio"]), 2)
        limits["max_fg_ratio"] = _round_limit(
            max(DEFAULT_OOD_NN["max_fg_ratio"], min(0.95, OOD_MARGIN * worst["max_fg_ratio"])), 2
        )
    return limits, {k: round(v, 4) for k, v in worst.items()}


def cv_ood_limits(stats: list[dict]) -> tuple[dict, dict]:
    """(limits, worst held-out values) for the classical track."""
    worst = {"max_area_ratio": max(s["area_ratio"] for s in stats),
             "max_mean_diff": max(s["mean_diff"] for s in stats),
             "max_aspect_diff": max(s["aspect_diff"] for s in stats)}
    limits = {
        "max_area_ratio": _round_limit(max(DEFAULT_OOD_CV["max_area_ratio"], OOD_MARGIN * worst["max_area_ratio"]), 2),
        "max_mean_diff": _round_limit(max(DEFAULT_OOD_CV["max_mean_diff"], OOD_MARGIN * worst["max_mean_diff"]), 1),
        "max_aspect_diff": DEFAULT_OOD_CV["max_aspect_diff"],
    }
    return limits, {k: round(v, 4) for k, v in worst.items()}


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
    kind: str = "object",
    diagnostic: bool = False,
) -> dict:
    """Run the hybrid-track calibration for a config and return the full report."""
    prep_cfg = cfg["preprocessing"]
    insp_cfg = cfg["inspection"]
    model_cfg = cfg.get("model", {})
    cal = {**DEFAULT_CALIBRATION, **(cfg.get("calibration") or {})}
    bank_seed = int(model_cfg.get("bank_seed", 42) if bank_seed is None else bank_seed)
    max_patches = int(model_cfg.get("max_patches", 15000))
    min_area = insp_cfg.get("min_defect_area_px", 120)
    morph = insp_cfg.get("morph_kernel_size", 5)
    extractor = extractor or ResNetPatchFeatureExtractor(device=model_cfg.get("device"))
    ref_dir = cfg["paths"]["reference_dir"]

    names, processed, raw = [], [], []
    for name, img in load_images(ref_dir):
        names.append(name)
        processed.append(prepare_nn_input(img, prep_cfg)[0])
        if estimate_strip:
            raw.append(img)
    if not processed:
        raise FileNotFoundError(f"No training images in {ref_dir}")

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
    budget = false_alarm_budget(cal["fp_budget"], len(val_idx))
    fails = {
        float(t): sum(len(postprocess_heatmap(h, t, min_area, morph)[0]) > 0 for h in heatmaps)
        for t in grid
    }
    threshold = next((t for t, n in fails.items() if n <= budget), None)

    report = {
        "track": "nn",
        "category_kind": kind,
        "config_paths": cfg["paths"],
        "preprocessing": {**nn_preprocess_kwargs(prep_cfg), "target_size": list(nn_preprocess_kwargs(prep_cfg)["target_size"])},
        "geometric_alignment": uses_geometric_alignment(prep_cfg),
        "calibration": cal,
        "bank_seed": bank_seed,
        "max_patches": max_patches,
        "min_defect_area_px": min_area,
        "morph_kernel_size": morph,
        "split": _split_report(ref_dir, names, fit_idx, val_idx, cal),
        "fp_budget_images": budget,
        "heldout_fail_count_by_threshold": {f"{t:.2f}": n for t, n in fails.items()},
        "heldout_peak_score": _quantiles([float(h.max()) for h in heatmaps]),
        "threshold_found": threshold is not None,
        "anomaly_threshold": threshold,
        "ood": None,
        "heldout_worst": None,
        "config_values": None,
    }
    if threshold is not None:
        stats = [nn_ood_stats(h, processed[i], float(h.max()), threshold) for h, i in zip(heatmaps, val_idx)]
        report["ood"], report["heldout_worst"] = nn_ood_limits(stats, kind)
        report["config_values"] = {"inspection": {"anomaly_threshold": threshold}, "ood": report["ood"]}
    if diagnostic:
        full = build_memory_bank(processed, extractor=extractor, max_patches=max_patches, seed=bank_seed)
        full_maps = [detect_nn_defects(processed[i], full, extractor, anomaly_threshold=np.inf)["heatmap"] for i in val_idx]
        report["diagnostic_full_reference"] = {
            "note": DIAGNOSTIC_NOTE,
            "heldout_peak_score": _quantiles([float(h.max()) for h in full_maps]),
            "heldout_fails_at_threshold": None if threshold is None else
            sum(len(postprocess_heatmap(h, threshold, min_area, morph)[0]) > 0 for h in full_maps),
        }
    if estimate_strip:
        report["strip_estimate"] = estimate_strip_half_height_ratio(raw, prep_cfg)
    return report


def calibrate_cv(cfg: dict, kind: str = "object", diagnostic: bool = False) -> dict:
    """Run the classical-track calibration for a config and return the full report."""
    prep_cfg = cfg["preprocessing"]
    insp_cfg = cfg["inspection"]
    cal = {**DEFAULT_CALIBRATION, **(cfg.get("calibration") or {})}
    min_area = insp_cfg.get("min_defect_area_px", 160)
    ref_dir = cfg["paths"]["reference_dir"]
    prep = cv_preprocess_kwargs(prep_cfg)

    names = [name for name, _ in load_images(ref_dir)]  # sorted file order, as load_images
    if not names:
        raise FileNotFoundError(f"No training images in {ref_dir}")
    fit_idx, val_idx = split_train(len(names), cal["split_seed"], cal["val_fraction"])
    fit_set, val_set = {names[i] for i in fit_idx}, [names[i] for i in val_idx]

    def processed(subset):
        for name, img in load_images(ref_dir):
            if name in subset:
                yield name, preprocess_image(img, **prep), img.shape[1::-1]

    mean_img, std_img, _ = accumulate_mean_std((n, x) for n, x, _ in processed(fit_set))
    val = {n: (x, wh) for n, x, wh in processed(set(val_set))}
    val_imgs = [val[n] for n in val_set]  # held-out order = split order

    budget = false_alarm_budget(cal["fp_budget"], len(val_imgs))
    abs_grid, mult_grid = cal["min_abs_diff_grid"], cal["std_multiplier_grid"]
    fails = {
        (a, m): sum(detect_defects(x, mean_img, std_img, m, a, min_area)[0] for x, _ in val_imgs)
        for a in abs_grid for m in mult_grid
    }
    chosen = next(((a, m) for a in abs_grid for m in mult_grid if fails[(a, m)] <= budget), None)

    ref_wh = (mean_img.shape[1], mean_img.shape[0])
    stats = [cv_ood_stats(x, mean_img, wh, ref_wh) for x, wh in val_imgs]
    report = {
        "track": "cv",
        "category_kind": kind,
        "config_paths": cfg["paths"],
        "preprocessing": prep,
        "reference_algorithm": "cv-ref/streaming-float64-v1",
        "calibration": cal,
        "min_defect_area_px": min_area,
        "split": _split_report(ref_dir, names, fit_idx, val_idx, cal),
        "fp_budget_images": budget,
        "heldout_fail_count": {f"{a}/{m}": n for (a, m), n in fails.items()},
        "threshold_found": chosen is not None,
        "min_abs_diff": None if chosen is None else chosen[0],
        "std_multiplier": None if chosen is None else chosen[1],
        "ood": None,
        "heldout_worst": None,
        "config_values": None,
    }
    report["ood"], report["heldout_worst"] = cv_ood_limits(stats)
    if chosen is not None:
        report["config_values"] = {
            "inspection": {"std_multiplier": chosen[1], "min_abs_diff": chosen[0]},
            "ood": report["ood"],
        }
    else:
        report["ood"] = None
    if diagnostic:
        full_mean, full_std, _ = accumulate_mean_std((n, x) for n, x, _ in processed(set(names)))
        report["diagnostic_full_reference"] = {
            "note": DIAGNOSTIC_NOTE,
            "heldout_fails_at_chosen": None if chosen is None else
            sum(detect_defects(x, full_mean, full_std, chosen[1], chosen[0], min_area)[0] for x, _ in val_imgs),
        }
    return report


def calibrate_config(
    config_path: str,
    device: str | None = None,
    bank_seed: int | None = None,
    estimate_strip: bool = False,
    diagnostic: bool = True,
    extractor: ResNetPatchFeatureExtractor | None = None,
) -> dict:
    """Calibrate one config (either track); adds the config path, its hash and the category kind."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    kind = category_kind(config_path)
    if cfg.get("model", {}).get("type") == "nn_resnet":
        if device:
            cfg.setdefault("model", {})["device"] = device
        report = calibrate_nn(cfg, bank_seed=bank_seed, extractor=extractor, estimate_strip=estimate_strip,
                              kind=kind, diagnostic=diagnostic)
    else:
        report = calibrate_cv(cfg, kind=kind, diagnostic=diagnostic)
    report["config"] = str(config_path)
    report["config_sha256"] = hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    return report


def _write_new(path: Path, text: str) -> None:
    if path.exists():
        raise FileExistsError(f"{path} already exists; calibration reports are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _report_name(report: dict) -> str:
    """<config>_seed<bank seed>.json (hybrid) or <config>_split<split seed>.json (classical)."""
    stem = Path(report["config"]).stem
    if report["track"] == "nn":
        return f"{stem}_seed{report['bank_seed']}.json"
    return f"{stem}_split{report['calibration']['split_seed']}.json"


def _summary_line(report: dict) -> str:
    if report["track"] == "nn":
        value = f"anomaly_threshold={report['anomaly_threshold']}"
    else:
        value = f"min_abs_diff={report['min_abs_diff']} std_multiplier={report['std_multiplier']}"
    found = "" if report["threshold_found"] else "  ** NO VALUE MEETS THE BUDGET **"
    return (f"{Path(report['config']).stem:<16} {value:<38} held-out {report['split']['n_heldout']:>3}, "
            f"budget {report['fp_budget_images']}{found}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate configs on train/good only (never reads test images)")
    parser.add_argument("--config", help="One config")
    parser.add_argument("--categories", nargs="+", help="Registry categories (configs pending calibration included)")
    parser.add_argument("--tracks", nargs="+", choices=["cv", "nn"], help="Restrict to these tracks")
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Device for the hybrid track")
    parser.add_argument("--bank-seed", type=int, default=None, help="Memory-bank sampling seed (default: config)")
    parser.add_argument("--estimate-strip", action="store_true", help="Also derive strip_half_height_ratio (NN)")
    parser.add_argument("--no-diagnostic", action="store_true", help="Skip the 100%% reference diagnostic")
    parser.add_argument("--out", help="Report path for --config (default results/calibration/<config>_seed<bank seed>.json, _split<seed> for cv)")
    parser.add_argument("--out-dir", help="New, empty folder for a batch run")
    args = parser.parse_args()

    if bool(args.config) == bool(args.categories):
        parser.error("give either --config or --categories")
    if args.config:
        report = calibrate_config(args.config, args.device, args.bank_seed, args.estimate_strip, not args.no_diagnostic)
        out = Path(args.out or f"results/calibration/{_report_name(report)}")
        _write_new(out, json.dumps(report, indent=2))
        print(_summary_line(report))
        print(f"config values: {report['config_values']}")
        print(f"Saved: {out}")
        return

    from src.registry import benchmark_configs
    from src.resources import environment_info

    configs = benchmark_configs(args.categories, args.tracks, include_pending=True)
    out_dir = Path(args.out_dir or "results/calibration/run")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} already exists and is not empty; reports are never overwritten")
    env = environment_info()
    env.update(configs=configs, device_requested=args.device)
    _write_new(out_dir / "environment.json", json.dumps(env, indent=2))
    extractor = None
    rows = []
    for i, cfg_path in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {cfg_path}", flush=True)
        if cfg_path.endswith("_nn.yaml") and extractor is None:
            extractor = ResNetPatchFeatureExtractor(device=args.device)
        report = calibrate_config(cfg_path, args.device, args.bank_seed, args.estimate_strip,
                                  not args.no_diagnostic, extractor if cfg_path.endswith("_nn.yaml") else None)
        _write_new(out_dir / _report_name(report), json.dumps(report, indent=2))
        print("  " + _summary_line(report), flush=True)
        rows.append({
            "config": Path(cfg_path).stem, "track": report["track"], "kind": report["category_kind"],
            "threshold_found": report["threshold_found"], "anomaly_threshold": report.get("anomaly_threshold"),
            "min_abs_diff": report.get("min_abs_diff"), "std_multiplier": report.get("std_multiplier"),
            "n_heldout": report["split"]["n_heldout"], "fp_budget_images": report["fp_budget_images"],
        })
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved: {out_dir}")


if __name__ == "__main__":
    main()
