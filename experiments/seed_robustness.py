"""Seed robustness of a hybrid-track configuration (e.g. screw v2.1 rotation + strip).

For every memory-bank sampling seed the whole method is re-run end to end:
  1. calibration on train/good only (src.calibrate: threshold + OOD limits),
  2. memory bank from all train/good images with that seed (temporary cache, project caches untouched),
  3. evaluation on the test set through src.pipeline.run_pipeline (same code path as src.evaluate).
Each seed runs in its own process, so peak RAM is measured per seed: once for calibration +
bank building, once for inference only (the HMI situation, bank loaded from cache).

    python -m experiments.seed_robustness --config configs/screw_nn.yaml --seeds 42 1 2

Writes results/seed_robustness/<config>.csv (one row per seed + mean and std).
The test set is only used for reporting; nothing is selected on it.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

METRICS = [
    "anomaly_threshold", "precision_pct", "recall_pct", "f1_pct", "auroc_pct", "mean_iou_pct",
    "mean_dice_pct", "tp", "tn", "fp", "fn", "latency_ms_mean", "latency_ms_p95",
    "peak_ram_build_mb", "peak_ram_inference_mb", "peak_vram_mb",
]


def peak_ram_mb() -> float | None:
    """Peak resident memory of this process in MB (Linux/macOS/Windows)."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2**20 if sys.platform == "darwin" else peak / 1024.0
    except ImportError:
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage")
            ]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(pmc)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2**20
    except Exception:
        return None


def peak_vram_mb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 2**20


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels == 1], scores[labels == 0]
    greater = np.sum(pos[:, None] > neg[None, :])
    ties = np.sum(pos[:, None] == neg[None, :])
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def build_stage(config: str, seed: int, workdir: Path) -> dict:
    """Calibrate on train/good and build the final bank into a temporary cache."""
    from src.calibrate import calibrate_nn
    from src.nn_detector import ResNetPatchFeatureExtractor
    from src.pipeline import get_nn_reference_from_config

    cfg = yaml.safe_load(open(config, encoding="utf-8"))
    extractor = ResNetPatchFeatureExtractor(device=cfg.get("model", {}).get("device"))
    report = calibrate_nn(cfg, bank_seed=seed, extractor=extractor)

    cfg.setdefault("model", {})["bank_seed"] = seed
    cfg["inspection"]["anomaly_threshold"] = report["anomaly_threshold"]
    cfg["ood"] = report["ood"]
    cfg["paths"]["reference_cache"] = str(workdir / f"bank_seed{seed}.npz")
    get_nn_reference_from_config(cfg, extractor, use_cache=False)
    seed_cfg = workdir / f"config_seed{seed}.yaml"
    seed_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return {"anomaly_threshold": report["anomaly_threshold"], "peak_ram_build_mb": peak_ram_mb(),
            "peak_vram_build_mb": peak_vram_mb(), "seed_config": str(seed_cfg)}


def inference_stage(seed_config: str) -> dict:
    """Evaluate on the test set exactly like src.evaluate, plus AUROC and latency percentiles."""
    from src.evaluate import _compute_pixel_metrics
    from src.pipeline import run_pipeline

    cfg = yaml.safe_load(open(seed_config, encoding="utf-8"))
    test_root = Path(cfg["paths"]["test_root_dir"])
    gt_root = Path(cfg["paths"].get("ground_truth_dir", test_root.parent / "ground_truth"))
    tp = tn = fp = fn = 0
    scores, labels, ious, dices, latencies = [], [], [], [], []
    for category_dir in sorted(d for d in test_root.iterdir() if d.is_dir()):
        defect = category_dir.name != "good"
        details = run_pipeline(seed_config, input_dir_override=str(category_dir), save_outputs=False, return_details=True)
        for filename, info in details.items():
            fail = info["status"] == "FAIL"
            tp += defect and fail
            tn += (not defect) and (not fail)
            fp += (not defect) and fail
            fn += defect and (not fail)
            scores.append(info["max_score"])
            labels.append(int(defect))
            latencies.append(info["latency_ms"])
            if defect:
                res = _compute_pixel_metrics(info["binary_mask"], gt_root / category_dir.name / f"{Path(filename).stem}_mask.png")
                if res is not None:
                    ious.append(res[0])
                    dices.append(res[1])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision_pct": 100 * precision, "recall_pct": 100 * recall, "f1_pct": 100 * f1,
        "auroc_pct": 100 * auroc(np.array(scores), np.array(labels)),
        "mean_iou_pct": 100 * float(np.mean(ious)), "mean_dice_pct": 100 * float(np.mean(dices)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
        "latency_ms_mean": float(np.mean(latencies)), "latency_ms_p95": float(np.percentile(latencies, 95)),
        "peak_ram_inference_mb": peak_ram_mb(), "peak_vram_mb": peak_vram_mb(),
    }


def _child(args: list[str]) -> dict:
    out = subprocess.run([sys.executable, "-m", "experiments.seed_robustness", *args],
                         check=True, capture_output=True, text=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-run calibration + evaluation for several bank seeds")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2])
    parser.add_argument("--out", default=None)
    parser.add_argument("--stage", choices=["build", "inference"], help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    parser.add_argument("--seed-config", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.stage == "build":
        print(json.dumps(build_stage(args.config, args.seed, Path(args.workdir))))
        return
    if args.stage == "inference":
        print(json.dumps(inference_stage(args.seed_config)))
        return

    workdir = Path(tempfile.mkdtemp(prefix="seed_robustness_"))
    rows = []
    try:
        for seed in args.seeds:
            print(f"[seed {seed}] calibration + memory bank ...", flush=True)
            built = _child(["--config", args.config, "--stage", "build", "--seed", str(seed), "--workdir", str(workdir)])
            print(f"[seed {seed}] test-set evaluation ...", flush=True)
            evaluated = _child(["--config", args.config, "--stage", "inference", "--seed-config", built["seed_config"]])
            vram = [v for v in (built["peak_vram_build_mb"], evaluated["peak_vram_mb"]) if v is not None]
            row = {"seed": seed, "anomaly_threshold": built["anomaly_threshold"],
                   "peak_ram_build_mb": built["peak_ram_build_mb"], **evaluated,
                   "peak_vram_mb": max(vram) if vram else None}
            rows.append(row)
            print(f"[seed {seed}] F1 {row['f1_pct']:.2f}%  P {row['precision_pct']:.2f}%  R {row['recall_pct']:.2f}%  "
                  f"AUROC {row['auroc_pct']:.2f}%  IoU {row['mean_iou_pct']:.2f}%  thr {row['anomaly_threshold']}", flush=True)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    summary = []
    for name, fn in (("mean", np.mean), ("std", lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0)):
        agg = {"seed": name}
        for m in METRICS:
            vals = [r[m] for r in rows if r.get(m) is not None]
            agg[m] = float(fn(vals)) if vals else None
        summary.append(agg)

    out = Path(args.out or f"results/seed_robustness/{Path(args.config).stem}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", *METRICS])
        writer.writeheader()
        for r in rows + summary:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ["seed", *METRICS]})
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
