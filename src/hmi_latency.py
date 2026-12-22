"""End-to-end latency of the HMI's inspection path, measured without the browser.

Runs src.hmi.inspect_for_hmi (the function app.py calls) on test images and records, per
image: file read, inference (preprocessing, model, back-projection), OOD check, rendering
(heatmap overlay, boxes) and their total. The reference load (or cache build) is measured
once per config, separately. Streamlit's own page rendering and the browser are not
included: that part cannot be timed from Python.

    python -m src.hmi_latency --categories carpet screw --device cuda --images 20

Writes environment.json, summary.csv and per_image.csv to a new folder
(default results/runs/<stamp>_<host>_<device>_hmi); existing results are never overwritten.
"""
import argparse
import csv
import datetime as dt
import json
import socket
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.hmi import inspect_for_hmi
from src.pipeline import Inspector, check_calibrated
from src.registry import benchmark_configs
from src.resources import environment_info, peak_ram_mb, peak_vram_mb, reset_peak_vram

SUMMARY_FIELDS = [
    "config", "device", "n_images", "reference_ms", "cache_built", "cache_status",
    "read_ms_mean", "inference_ms_mean", "inference_ms_p95", "ood_ms_mean", "render_ms_mean",
    "e2e_ms_mean", "e2e_ms_p95", "e2e_ms_max", "first_e2e_ms", "peak_ram_mb", "peak_vram_mb",
]
PER_IMAGE_FIELDS = ["config", "file", "status", "read_ms", "inference_ms", "ood_ms", "render_ms", "e2e_ms"]


def sample_test_images(test_root: str | Path, n: int) -> list[Path]:
    """n test images spread evenly over the sorted list of all test images (deterministic)."""
    files = sorted(p for p in Path(test_root).rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if n <= 0 or n >= len(files):
        return files
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    return [files[i] for i in idx]


def measure_config(config_path: str, n_images: int, device: str | None, extractor=None) -> tuple[dict, list[dict]]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    check_calibrated(cfg, config_path)
    is_nn = cfg.get("model", {}).get("type") == "nn_resnet"
    reset_peak_vram()
    info: dict = {}
    t0 = time.perf_counter()
    inspector = Inspector(cfg, extractor=extractor if is_nn else None, device=device, info=info)
    reference_ms = (time.perf_counter() - t0) * 1000.0
    threshold = float(cfg["inspection"]["anomaly_threshold" if is_nn else "std_multiplier"])

    rows = []
    for path in sample_test_images(cfg["paths"]["test_root_dir"], n_images):
        t_read = time.perf_counter()
        img = cv2.imread(str(path))
        read_ms = (time.perf_counter() - t_read) * 1000.0
        out = inspect_for_hmi(img, inspector, threshold)
        t = out["timings_ms"]
        rows.append({
            "config": Path(config_path).stem,
            "file": str(path.relative_to(cfg["paths"]["test_root_dir"])),
            "status": out["status"],
            "read_ms": read_ms,
            "inference_ms": t["inference"],
            "ood_ms": t["ood"],
            "render_ms": t["render"],
            "e2e_ms": read_ms + t["total"],
        })
    e2e = np.array([r["e2e_ms"] for r in rows])
    inf = np.array([r["inference_ms"] for r in rows])
    summary = {
        "config": Path(config_path).stem,
        "device": str(getattr(inspector.extractor, "device", "cpu")) if is_nn else "cpu",
        "n_images": len(rows),
        "reference_ms": reference_ms,
        "cache_built": info.get("cache_built"),
        "cache_status": info.get("cache_status"),
        "read_ms_mean": float(np.mean([r["read_ms"] for r in rows])),
        "inference_ms_mean": float(inf.mean()),
        "inference_ms_p95": float(np.percentile(inf, 95)),
        "ood_ms_mean": float(np.mean([r["ood_ms"] for r in rows])),
        "render_ms_mean": float(np.mean([r["render_ms"] for r in rows])),
        "e2e_ms_mean": float(e2e.mean()),
        "e2e_ms_p95": float(np.percentile(e2e, 95)),
        "e2e_ms_max": float(e2e.max()),
        "first_e2e_ms": float(e2e[0]),
        "peak_ram_mb": peak_ram_mb(),
        "peak_vram_mb": peak_vram_mb(),
    }
    return summary, rows


def _round(row: dict) -> dict:
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="HMI inspection latency (no browser), per config")
    parser.add_argument("--categories", nargs="+", help="Registry categories (default: all)")
    parser.add_argument("--tracks", nargs="+", choices=["cv", "nn"])
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Device for the hybrid track")
    parser.add_argument("--images", type=int, default=20, help="Test images per config, spread evenly (0 = all)")
    parser.add_argument("--out-dir", help="New, empty folder (default results/runs/<stamp>_<host>_<device>_hmi)")
    args = parser.parse_args()

    configs = benchmark_configs(args.categories, args.tracks)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out_dir or f"results/runs/{stamp}_{socket.gethostname()}_{args.device or 'auto'}_hmi")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists and is not empty; results are never overwritten")
    out.mkdir(parents=True, exist_ok=True)
    env = environment_info()
    env.update(configs=configs, device_requested=args.device, images_per_config=args.images,
               measured="src.hmi.inspect_for_hmi (coords v3) + file read; reference load timed separately")
    (out / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    extractor = None
    summaries, all_rows = [], []
    for i, cfg_path in enumerate(configs, start=1):
        print(f"[{i}/{len(configs)}] {cfg_path}", flush=True)
        if cfg_path.endswith("_nn.yaml") and extractor is None:
            from src.nn_detector import ResNetPatchFeatureExtractor

            extractor = ResNetPatchFeatureExtractor(device=args.device)
        summary, rows = measure_config(cfg_path, args.images, args.device, extractor)
        summaries.append(summary)
        all_rows.extend(rows)
        print(f"  reference {summary['reference_ms']:.0f} ms ({summary['cache_status']}), "
              f"e2e mean {summary['e2e_ms_mean']:.1f} ms, p95 {summary['e2e_ms_p95']:.1f} ms", flush=True)

    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(_round(s) for s in summaries)
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_IMAGE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(_round(r) for r in all_rows)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
