"""Run from automated-qc-inspection with the project's Python environment.
python screw_experiment.py [--config configs/screw_nn.yaml] [--data data/raw/screw]
Classification only. No cache writes or changes to application settings.
"""
import argparse
import csv
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
import yaml
from src.preprocessing import preprocess_image, _segment_silhouette, _apply_clahe_bgr


def prepare(image, mode, cfg):
    k = cfg.get("blur_kernel_size", 9)
    bg = cfg.get("bg_mode", "auto")
    cutoff = cfg.get("bg_threshold", 210)
    clahe = cfg.get("use_clahe", True)
    size = tuple(cfg.get("target_size") or [224, 224])
    if mode == "detail":
        size = (448, 224)

    def original():
        return preprocess_image(image, kernel_size=k, bg_threshold=cutoff,
                                color_space="rgb", bg_mode=bg, use_clahe=clahe,
                                target_size=size)

    if mode == "baseline":
        return original(), False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = _segment_silhouette(cv2.GaussianBlur(gray, (k, k), 0), bg, cutoff)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return original(), True
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if not 0.01 < stats[idx, cv2.CC_STAT_AREA] / mask.size < 0.8:
        return original(), True
    y, x = np.where(labels == idx)
    points = np.column_stack((x, y)).astype(float)
    values, axes = np.linalg.eigh(np.cov(points.T))
    if values[1] < 2 * values[0]:
        return original(), True
    u = axes[:, 1]
    v = np.array([-u[1], u[0]])
    projected = points @ np.stack((u, v)).T
    # Place the wider end (head) on the left, resolving the 180 degree ambiguity.
    a, b = projected.T
    span = np.ptp(a)
    if np.ptp(b[a > a.max() - .22*span]) > np.ptp(b[a < a.min() + .22*span]):
        u, v, projected = -u, -v, -projected
    center = (projected.min(0) + projected.max(0)) / 2
    scale = np.min((np.array(size) - 1) / (1.16 * (np.ptp(projected, axis=0) + 1)))
    matrix = np.column_stack((scale * np.stack((u, v)), (np.array(size)-1)/2 - scale*center))
    source = _apply_clahe_bgr(image) if clahe else image
    if scale < .8:
        source = cv2.GaussianBlur(source, (0, 0), .45 / scale)
    aligned = cv2.warpAffine(source, matrix, size, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB), False


def stage(heat, threshold, kernel, area):
    raw = (heat > threshold).astype(np.uint8)
    if not raw.any():
        return "below_peak"
    clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    contours = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:
        return "removed_by_opening"
    if max(map(cv2.contourArea, contours)) < area:
        return "small_after_opening"
    return "FAIL"


def calibrate(maps, kernel, area):
    # Smallest threshold (within bisection tolerance) with <=5% empirical holdout FPR.
    low, high = 0., max(float(h.max()) for h in maps)
    for _ in range(20):
        mid = (low + high) / 2
        hits = sum(stage(h, mid, kernel, area) == "FAIL" for h in maps)
        if hits > len(maps) // 20:
            low = mid
        else:
            high = mid
    return high


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/screw_nn.yaml"))
    parser.add_argument("--data", type=Path, help="MVTec screw directory")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    if not cfg:
        print("YAML bulunamadı veya boş. Varsayılan deney ayarları kullanılıyor.")
    paths = cfg.get("paths", {})
    train = args.data/"train/good" if args.data else Path(paths.get("reference_dir", "data/raw/screw/train/good"))
    test = args.data/"test" if args.data else Path(paths.get("test_root_dir", "data/raw/screw/test"))
    files = sorted(train.glob("*.png"))
    samples = sorted(test.glob("*/*.png"))
    if len(files) < 40 or not samples or {p.parent.name == "good" for p in samples} != {True, False}:
        raise SystemExit(f"Veriyi kontrol et: {train} ({len(files)}), {test} ({len(samples)}). --data ile screw klasörünü belirt.")
    from src.nn_detector import ResNetPatchFeatureExtractor, build_memory_bank, detect_nn_defects
    extractor = ResNetPatchFeatureExtractor()
    np.random.default_rng(42).shuffle(files)
    count = max(20, len(files)//5)
    valid, fit = files[:count], files[count:]
    prep, insp = cfg.get("preprocessing", {}), cfg.get("inspection", {})
    cap = cfg.get("model", {}).get("max_patches", 15000)
    area, k = insp.get("min_defect_area_px", 120), insp.get("morph_kernel_size", 5)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = Path("results") / datetime.now().strftime("screw_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(out, flush=True)
    (out/"split.txt").write_text("\n".join(f"{group} {p.name}" for group, seq in
        [("fit",fit), ("validation",valid)] for p in seq), encoding="utf8")
    with (out/"summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("mode threshold validation_fp validation_n TP FP FN TN precision recall F1 below_peak removed_by_opening small_after_opening fallback_total".split())
        for mode in ("baseline", "aligned", "detail"):
            print(mode, flush=True)
            fallback = []
            def read(p):
                img = cv2.imread(str(p))
                if img is None:
                    raise ValueError(str(p))
                rgb, failed = prepare(img, mode, prep)
                if failed:
                    fallback.append(str(p))
                return rgb

            refs = [read(p) for p in fit]
            cv2.imwrite(str(out/f"{mode}.jpg"), cv2.cvtColor(np.vstack(refs[:5]), cv2.COLOR_RGB2BGR))
            bank = build_memory_bank(refs, extractor, max_patches=cap, seed=42)
            def score(p):
                return detect_nn_defects(read(p), bank, extractor, anomaly_threshold=1.,
                    min_defect_area_px=area, morph_kernel_size=k)["heatmap"]

            maps = [score(p) for p in valid]
            threshold = calibrate(maps, kernel, area)
            val_fp = sum(stage(h, threshold, kernel, area) == "FAIL" for h in maps)
            tp = fp = fn = tn = 0
            reasons = dict.fromkeys(["below_peak","removed_by_opening","small_after_opening"], 0)
            with (out/f"{mode}.csv").open("w", newline="", encoding="utf8") as detail:
                rows = csv.writer(detail)
                rows.writerow(["class","file","peak","stage","fallback"])
                for p in samples:
                    heat = score(p)
                    result = stage(heat, threshold, kernel, area)
                    rows.writerow([p.parent.name,p.name,float(heat.max()),result,str(p) in fallback])
                    if p.parent.name == "good":
                        if result == "FAIL":
                            fp += 1
                        else:
                            tn += 1
                    elif result == "FAIL":
                        tp += 1
                    else:
                        fn += 1
                        reasons[result] += 1
            line = [mode,threshold,val_fp,count,tp,fp,fn,tn,tp/max(tp+fp,1),
                    tp/(tp+fn),2*tp/(2*tp+fp+fn),*reasons.values(),len(fallback)]
            writer.writerow(line)
            f.flush()
            print(line, flush=True)
            (out/f"{mode}_fallback.txt").write_text("\n".join(fallback), encoding="utf8")


if __name__ == "__main__":
    run()
