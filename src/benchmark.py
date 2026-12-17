"""Versioned benchmark runs that never overwrite earlier results (QC-003).

Each run writes into its own folder:
  environment.json   commit, library versions, device, arguments
  configs/<cfg>.json per-config metrics, provenance and per-image records
  summary.csv        one row per config
  per_image.csv      one row per test image
Every config runs in its own process by default, so peak RAM and VRAM are per config.

Metrics:
  decision view  (pipeline PASS/FAIL, the definition of the published numbers):
                 accuracy, precision, recall, F1, IoU, Dice
  HMI view       (src.ood INVALID rule applied as in the Streamlit app):
                 INVALID counts, coverage = share of images not INVALID, strict
                 precision/recall/F1 with defective->INVALID = FN and good->INVALID = FP
  AUROC          from threshold-free continuous scores (hybrid: heatmap peak;
                 classical: src.inspection.defect_score)
  time           reference build (only when built in this run), per-image inference,
                 end-to-end per image (file read + inference + OOD rule)
"""
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from src.cache_signature import data_fingerprint
from src.resources import environment_info, peak_ram_mb, peak_vram_mb, reset_peak_vram

SUMMARY_FIELDS = [
    "config", "coords", "device", "n_images", "accuracy_pct", "precision_pct", "recall_pct", "f1_pct",
    "auroc_pct", "mean_iou_pct", "mean_dice_pct", "tp", "tn", "fp", "fn",
    "invalid_good", "invalid_defect", "coverage_pct", "strict_precision_pct", "strict_recall_pct", "strict_f1_pct",
    "latency_ms_mean", "latency_ms_p95", "fps", "e2e_ms_mean", "e2e_ms_p95", "e2e_fps",
    "build_s", "cache_built", "cache_status", "peak_ram_mb", "peak_vram_mb", "bank_seed", "data_sha256",
]
PER_IMAGE_FIELDS = [
    "config", "category", "file", "defect", "status", "hmi_status", "score", "iou", "dice",
    "latency_ms", "read_ms", "ood_ms", "e2e_ms",
]


def auroc(scores: list[float], labels: list[int]) -> float | None:
    """Probability that a random defective image scores higher than a random good one (ties 1/2)."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0 or np.isnan(s).any():
        return None
    greater = np.sum(pos[:, None] > neg[None, :])
    ties = np.sum(pos[:, None] == neg[None, :])
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def summarize(records: list[dict]) -> dict:
    """Metrics from per-image records (keys: defect, status, hmi_status, score, iou, dice, times)."""
    n = len(records)
    d = [r["defect"] for r in records]
    fail = [r["status"] == "FAIL" for r in records]
    tp = sum(a and b for a, b in zip(d, fail))
    tn = sum((not a) and (not b) for a, b in zip(d, fail))
    fp = sum((not a) and b for a, b in zip(d, fail))
    fn = sum(a and (not b) for a, b in zip(d, fail))
    precision, recall, f1 = _prf(tp, fp, fn)

    hmi = [r["hmi_status"] for r in records]
    invalid_good = sum((not a) and h == "INVALID" for a, h in zip(d, hmi))
    invalid_defect = sum(a and h == "INVALID" for a, h in zip(d, hmi))
    s_tp = sum(a and h == "FAIL" for a, h in zip(d, hmi))
    s_fn = sum(a and h != "FAIL" for a, h in zip(d, hmi))  # PASS or INVALID: a missed defect
    s_fp = sum((not a) and h != "PASS" for a, h in zip(d, hmi))  # FAIL or INVALID: a good part rejected
    s_precision, s_recall, s_f1 = _prf(s_tp, s_fp, s_fn)

    ious = [r["iou"] for r in records if r["defect"] and r.get("iou") is not None]
    dices = [r["dice"] for r in records if r["defect"] and r.get("dice") is not None]
    lat = np.array([r["latency_ms"] for r in records], dtype=float)
    e2e = np.array([r["e2e_ms"] for r in records], dtype=float)
    au = auroc([r["score"] for r in records], [int(x) for x in d])
    pct = lambda v: None if v is None else round(100.0 * v, 2)
    return {
        "n_images": n,
        "accuracy_pct": pct((tp + tn) / n if n else 0.0),
        "precision_pct": pct(precision), "recall_pct": pct(recall), "f1_pct": pct(f1),
        "auroc_pct": pct(au),
        "mean_iou_pct": pct(float(np.mean(ious)) if ious else 0.0),
        "mean_dice_pct": pct(float(np.mean(dices)) if dices else 0.0),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "invalid_good": invalid_good, "invalid_defect": invalid_defect,
        "coverage_pct": pct(1.0 - (invalid_good + invalid_defect) / n if n else 0.0),
        "strict_precision_pct": pct(s_precision), "strict_recall_pct": pct(s_recall), "strict_f1_pct": pct(s_f1),
        "latency_ms_mean": round(float(lat.mean()), 2) if n else None,
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 2) if n else None,
        "fps": round(1000.0 / float(lat.mean()), 1) if n and lat.mean() > 0 else None,
        "e2e_ms_mean": round(float(e2e.mean()), 2) if n else None,
        "e2e_ms_p95": round(float(np.percentile(e2e, 95)), 2) if n else None,
        "e2e_fps": round(1000.0 / float(e2e.mean()), 1) if n and e2e.mean() > 0 else None,
    }


def evaluate_config(
    config_path: str, device: str | None = None, coords: str = "v2", cache_dir: str | None = None
) -> dict:
    """Run one config over its whole test set; returns metrics, provenance and per-image records."""
    from src.evaluate import _compute_pixel_metrics
    from src.pipeline import run_pipeline

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    test_root = Path(cfg["paths"]["test_root_dir"])
    if not test_root.exists():
        raise FileNotFoundError(f"Test dataset directory not found: {test_root}")
    gt_root = Path(cfg["paths"].get("ground_truth_dir", test_root.parent / "ground_truth"))

    reset_peak_vram()
    t0 = time.perf_counter()
    records, run_info = [], None
    for category_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        info: dict = {}
        details = run_pipeline(
            config_path, input_dir_override=str(category_dir), save_outputs=False, return_details=True,
            device=device, coords=coords, cache_dir=cache_dir, run_info=info,
        )
        run_info = run_info or info  # the first call is the one that may build the reference
        defect = category_dir.name != "good"
        for filename, r in details.items():
            iou = dice = None
            if defect:
                res = _compute_pixel_metrics(r["binary_mask"], gt_root / category_dir.name / f"{Path(filename).stem}_mask.png")
                if res is not None:
                    iou, dice = res
            records.append({
                "category": category_dir.name, "file": filename, "defect": defect,
                "status": r["status"], "hmi_status": r["hmi_status"],
                "score": None if r["score"] is None else float(r["score"]),
                "iou": iou, "dice": dice,
                "latency_ms": r["latency_ms"], "read_ms": r["read_ms"], "ood_ms": r["ood_ms"], "e2e_ms": r["e2e_ms"],
            })
    metrics = summarize(records)
    data = (run_info or {}).get("data") or {}
    return {
        "config": Path(config_path).stem,
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest(),
        "coords": coords,
        "device": (run_info or {}).get("device"),
        "bank_seed": cfg.get("model", {}).get("bank_seed", 42) if cfg.get("model", {}).get("type") == "nn_resnet" else None,
        "reference": run_info,
        "test_data": data_fingerprint(test_root, recursive=True),
        "ground_truth": data_fingerprint(gt_root, recursive=True),
        "metrics": metrics,
        "build_s": (run_info or {}).get("build_s"),
        "cache_built": (run_info or {}).get("cache_built"),
        "cache_status": (run_info or {}).get("cache_status"),
        "data_sha256": data.get("sha256"),
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_ram_mb": peak_ram_mb(),
        "peak_vram_mb": peak_vram_mb(),
        "records": records,
    }


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def default_run_dir(coords: str, device: str | None) -> Path:
    import datetime as dt
    import socket

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("results/runs") / f"{stamp}_{socket.gethostname()}_{device or 'auto'}_{coords}"


def run_suite(
    configs: list[str],
    out_dir: str | Path,
    device: str | None = None,
    coords: str = "v2",
    cache_dir: str | None = None,
    isolate: bool = True,
) -> list[dict]:
    """Evaluate several configs into a new folder; refuses a folder that already has content."""
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists and is not empty; earlier results are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    env.update(configs=configs, device_requested=device, coords=coords, cache_dir=cache_dir, isolate=isolate)
    write_json(out / "environment.json", env)

    results = []
    for i, cfg_path in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {cfg_path} (coords={coords}, device={device or 'auto'})", flush=True)
        cfg_json = out / "configs" / f"{Path(cfg_path).stem}.json"
        if isolate:
            cmd = [sys.executable, "-m", "src.evaluate", "--config", cfg_path, "--json", str(cfg_json), "--coords", coords]
            if device:
                cmd += ["--device", device]
            if cache_dir:
                cmd += ["--cache-dir", cache_dir]
            subprocess.run(cmd, check=True)
            result = json.loads(cfg_json.read_text(encoding="utf-8"))
        else:
            result = evaluate_config(cfg_path, device=device, coords=coords, cache_dir=cache_dir)
            write_json(cfg_json, result)
        results.append(result)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in results:
            row = {**r["metrics"], **{k: r.get(k) for k in SUMMARY_FIELDS if k in r}}
            writer.writerow({k: row.get(k) for k in SUMMARY_FIELDS})
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PER_IMAGE_FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in results:
            for rec in r["records"]:
                writer.writerow({"config": r["config"], **{k: rec.get(k) for k in PER_IMAGE_FIELDS if k != "config"}})

    print(f"\n{'config':<16} {'F1%':>6} {'AUROC%':>7} {'IoU%':>6} {'INV':>4} {'strictF1%':>9} {'ms':>7} {'e2e ms':>7}")
    for r in results:
        m = r["metrics"]
        au = "-" if m["auroc_pct"] is None else f"{m['auroc_pct']:.2f}"
        print(f"{r['config']:<16} {m['f1_pct']:>6.2f} {au:>7} {m['mean_iou_pct']:>6.2f} "
              f"{m['invalid_good'] + m['invalid_defect']:>4} {m['strict_f1_pct']:>9.2f} "
              f"{m['latency_ms_mean']:>7.2f} {m['e2e_ms_mean']:>7.2f}")
    print(f"\nSaved: {out}")
    return results
