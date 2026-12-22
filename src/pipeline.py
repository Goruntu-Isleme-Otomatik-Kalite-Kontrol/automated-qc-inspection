import csv
import time
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.acquisition import load_images, load_images_timed
from src.preprocessing import preprocess_image, preprocess_with_transform
from src.inspection import defect_score, detect_defects
from src.postprocessing import annotate_and_save
from src.geometry import boxes_to_original, map_boxes_to_original, warp_to_original
from src.cache_signature import (
    CV_REF_ALGORITHM_STACK,
    cache_policy,
    compare,
    cv_signature,
    data_fingerprint,
    encode_signature,
    nn_signature,
    read_signature,
    weights_fingerprint,
)
from src.ood import (
    DEFAULT_OOD_CV,
    DEFAULT_OOD_NN,
    cv_diff_map,
    cv_is_ood,
    cv_ood_stats_from_diff,
    nn_is_ood,
    nn_ood_stats,
    ood_limits,
)
from src.nn_detector import (
    ResNetPatchFeatureExtractor,
    build_memory_bank,
    save_memory_bank,
    load_memory_bank,
    load_memory_bank_metadata,
    detect_nn_defects,
)

NN_BANK_FORMAT = "qc-nn-bank/v2.1"


def uses_geometric_alignment(prep_cfg: dict) -> bool:
    """True when the v2.1 rotation alignment (and optional strip crop) is enabled in the config."""
    return bool(prep_cfg.get("align_rotation", False))


def nn_preprocess_kwargs(prep_cfg: dict) -> dict:
    """Hybrid-track preprocessing settings read from one place.

    Used for memory-bank building, threshold calibration, evaluation and the Streamlit HMI,
    so every stage preprocesses images in exactly the same way.
    """
    return {
        "kernel_size": prep_cfg.get("blur_kernel_size", 9),
        "bg_threshold": prep_cfg.get("bg_threshold", 210),
        "color_space": "rgb",
        "bg_mode": prep_cfg.get("bg_mode", "auto"),
        "use_clahe": prep_cfg.get("use_clahe", False),
        "target_size": tuple(prep_cfg.get("target_size", [224, 224])),
        "align_rotation": bool(prep_cfg.get("align_rotation", False)),
        "strip_half_height_ratio": prep_cfg.get("strip_half_height_ratio"),
        **_centering_kwarg(prep_cfg),
    }


def _centering_kwarg(prep_cfg: dict) -> dict:
    """{'centering': ...} only when the config sets it, so existing configs and their cache
    signatures are byte-for-byte unchanged."""
    return {"centering": str(prep_cfg["centering"]).lower()} if "centering" in prep_cfg else {}


def cv_preprocess_kwargs(prep_cfg: dict) -> dict:
    """Classical-track preprocessing settings (full resolution, as the reference is built)."""
    return {
        "kernel_size": prep_cfg["blur_kernel_size"],
        "bg_threshold": prep_cfg.get("bg_threshold", 210),
        "color_space": prep_cfg.get("color_space", "gray"),
        "bg_mode": prep_cfg.get("bg_mode", "auto"),
        "use_clahe": prep_cfg.get("use_clahe", False),
        **_centering_kwarg(prep_cfg),
    }


def prepare_nn_input(image: np.ndarray, prep_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess one image for the hybrid track; returns (rgb_image, original->processed affine)."""
    return preprocess_with_transform(image, **nn_preprocess_kwargs(prep_cfg))


def nn_bank_signature(prep_cfg: dict, model_cfg: dict) -> dict:
    """Everything a memory bank depends on; stored in the cache and compared before reuse."""
    prep = nn_preprocess_kwargs(prep_cfg)
    prep["target_size"] = list(prep["target_size"])
    return {
        "format": NN_BANK_FORMAT,
        "backbone": "resnet18:layer2+layer3",
        "preprocessing": prep,
        "max_patches": int(model_cfg.get("max_patches", 15000)),
        "bank_seed": int(model_cfg.get("bank_seed", 42)),
    }


def nn_bank_cache_is_valid(cache_path: str | Path, prep_cfg: dict, model_cfg: dict) -> bool:
    """Can this cache file be used with these settings?

    v2 configs (no rotation alignment) keep the original behaviour: an existing file is used.
    v2.1 configs only accept a cache whose stored signature matches the current settings,
    so a bank built with other preprocessing is never used by mistake.
    """
    path = Path(cache_path)
    if not path.exists():
        return False
    if not uses_geometric_alignment(prep_cfg):
        return True
    return load_memory_bank_metadata(path) == nn_bank_signature(prep_cfg, model_cfg)


def get_statistical_reference(
    ref_dir: str,
    cache_path: str,
    kernel_size: int,
    bg_threshold: int,
    color_space: str = "gray",
    bg_mode: str = "auto",
    use_clahe: bool = False,
    use_cache: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    cache_file = Path(cache_path)
    if use_cache and cache_file.exists():
        data = np.load(cache_file)
        return data["mean_img"], data["std_img"]

    stack = []
    for _, img in load_images(ref_dir):
        processed = preprocess_image(
            img,
            kernel_size=kernel_size,
            bg_threshold=bg_threshold,
            color_space=color_space,
            bg_mode=bg_mode,
            use_clahe=use_clahe,
        )
        stack.append(processed.astype(np.float32))

    if not stack:
        raise FileNotFoundError(f"No reference images found in: {ref_dir}")

    arr = np.stack(stack, axis=0)
    mean_img = np.mean(arr, axis=0)
    std_img = np.std(arr, axis=0)

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_file, mean_img=mean_img, std_img=std_img)
    return mean_img, std_img


def accumulate_mean_std(arrays) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-pixel mean and population standard deviation of equally shaped arrays, with running
    float64 sums (constant memory); returns float32 arrays and the count."""
    total = total_sq = None
    n = 0
    for name, arr in arrays:
        x = np.asarray(arr).astype(np.float64)
        if total is None:
            total, total_sq = np.zeros_like(x), np.zeros_like(x)
        elif x.shape != total.shape:
            raise ValueError(f"{name}: shape {x.shape} differs from the first reference image {total.shape}")
        total += x
        total_sq += x * x
        n += 1
    if n == 0:
        raise FileNotFoundError("No reference images")
    mean = total / n
    std = np.sqrt(np.maximum(total_sq / n - mean * mean, 0.0))
    return mean.astype(np.float32), std.astype(np.float32), n


def compute_statistical_reference_streaming(
    ref_dir: str, prep_kwargs: dict
) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-pixel mean and standard deviation with running float64 sums (constant memory).

    Same statistics as get_statistical_reference's np.stack version (population std), without
    holding every training image in memory; returns float32 arrays and the image count.
    """
    try:
        return accumulate_mean_std(
            (name, preprocess_image(img, **prep_kwargs)) for name, img in load_images(ref_dir)
        )
    except FileNotFoundError:
        raise FileNotFoundError(f"No reference images found in: {ref_dir}") from None


def get_statistical_reference_from_config(
    cfg: dict, use_cache: bool = True, info: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Classical-track reference for a config.

    Legacy configs call get_statistical_reference exactly as before. Configs with
    `cache_policy: strict` use the streaming computation and a signed cache.
    """
    info = info if info is not None else {}
    prep_cfg = cfg["preprocessing"]
    ref_dir, cache_path = cfg["paths"]["reference_dir"], Path(cfg["paths"]["reference_cache"])
    info.update(track="cv", cache_path=str(cache_path), policy=cache_policy(cfg), build_s=None)

    if cache_policy(cfg) != "strict":
        existed = cache_path.exists() and use_cache
        t0 = time.perf_counter()
        mean_img, std_img = get_statistical_reference(
            ref_dir,
            str(cache_path),
            prep_cfg["blur_kernel_size"],
            prep_cfg["bg_threshold"],
            color_space=prep_cfg.get("color_space", "gray"),
            bg_mode=prep_cfg.get("bg_mode", "auto"),
            use_clahe=prep_cfg.get("use_clahe", False),
            use_cache=use_cache,
        )
        info.update(
            cache_built=not existed,
            build_s=None if existed else time.perf_counter() - t0,
            cache_status="legacy: existing file used" if existed else "legacy: built",
            algorithm=CV_REF_ALGORITHM_STACK,
            data=data_fingerprint(ref_dir),
        )
        return mean_img, std_img

    prep = cv_preprocess_kwargs(prep_cfg)
    data = data_fingerprint(ref_dir)
    expected = cv_signature(prep, data)
    info.update(algorithm=expected["algorithm"], data=data)
    if use_cache and cache_path.exists():
        usable, reason = compare(read_signature(cache_path), expected)
        if usable:
            with np.load(cache_path) as ref:
                info.update(cache_built=False, cache_status=reason)
                return ref["mean_img"], ref["std_img"]
        if data is None:
            raise FileNotFoundError(f"{cache_path}: {reason}; reference images to rebuild it are missing: {ref_dir}")
        print(f"[cache] {cache_path}: {reason}; rebuilding.", flush=True)
    if data is None:
        raise FileNotFoundError(f"Reference images not found: {ref_dir}")
    t0 = time.perf_counter()
    mean_img, std_img, _ = compute_statistical_reference_streaming(ref_dir, prep)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, mean_img=mean_img, std_img=std_img, metadata_json=encode_signature(expected))
    info.update(cache_built=True, build_s=time.perf_counter() - t0, cache_status="built (strict)")
    return mean_img, std_img


def get_nn_reference(
    ref_dir: str,
    cache_path: str,
    extractor: ResNetPatchFeatureExtractor,
    kernel_size: int = 9,
    bg_threshold: int = 210,
    bg_mode: str = "auto",
    use_clahe: bool = True,
    target_size: tuple[int, int] = (224, 224),
    max_patches: int = 15000,
    use_cache: bool = True,
    align_rotation: bool = False,
    strip_half_height_ratio: float | None = None,
    bank_seed: int = 42,
    metadata: dict | None = None,
    centering: str = "centroid",
) -> np.ndarray:
    """Load the memory bank from cache, or build it from ref_dir (train/good) and cache it.

    When metadata is given (v2.1), a cached bank is only reused if its stored metadata
    matches; otherwise it is rebuilt from ref_dir.
    """
    cache_file = Path(cache_path)
    if use_cache and cache_file.exists():
        if metadata is None or load_memory_bank_metadata(cache_file) == metadata:
            return load_memory_bank(cache_file)
        if not Path(ref_dir).exists():
            raise FileNotFoundError(
                f"Cache {cache_file} was built with different preprocessing settings and the "
                f"reference images needed to rebuild it are missing: {ref_dir}"
            )
        print(f"[cache] {cache_file} does not match the current settings; rebuilding.", flush=True)

    train_rgb = []
    for _, img in load_images(ref_dir):
        processed = preprocess_image(
            img,
            kernel_size=kernel_size,
            bg_threshold=bg_threshold,
            color_space="rgb",
            bg_mode=bg_mode,
            use_clahe=use_clahe,
            target_size=target_size,
            align_rotation=align_rotation,
            strip_half_height_ratio=strip_half_height_ratio,
            centering=centering,
        )
        train_rgb.append(processed)

    if not train_rgb:
        raise FileNotFoundError(f"No reference images found in: {ref_dir}")

    memory_bank = build_memory_bank(
        train_rgb, extractor=extractor, max_patches=max_patches, seed=bank_seed
    )
    save_memory_bank(cache_file, memory_bank, metadata=metadata)
    return memory_bank


def nn_strict_signature(cfg: dict, extractor: ResNetPatchFeatureExtractor) -> dict:
    prep_cfg = cfg["preprocessing"]
    prep = nn_preprocess_kwargs(prep_cfg)
    prep.setdefault("centering", "centroid")
    return nn_signature(
        prep, cfg.get("model", {}), weights_fingerprint(extractor), data_fingerprint(cfg["paths"]["reference_dir"])
    )


def get_nn_reference_from_config(
    cfg: dict,
    extractor: ResNetPatchFeatureExtractor,
    use_cache: bool = True,
    info: dict | None = None,
) -> np.ndarray:
    """Memory bank for a hybrid-track config (used by the pipeline and the Streamlit HMI)."""
    info = info if info is not None else {}
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg.get("model", {})
    prep = nn_preprocess_kwargs(prep_cfg)
    cache_path = Path(cfg["paths"]["reference_cache"])
    strict = cache_policy(cfg) == "strict"
    info.update(track="nn", cache_path=str(cache_path), policy=cache_policy(cfg), build_s=None,
                device=str(extractor.device))

    if strict:
        metadata = nn_strict_signature(cfg, extractor)
        info.update(data=metadata["data"], weights=metadata["weights"], algorithm=metadata["algorithm"])
        if use_cache and cache_path.exists():
            usable, reason = compare(read_signature(cache_path), metadata)
            if usable:
                info.update(cache_built=False, cache_status=reason)
                return load_memory_bank(cache_path)
            if metadata["data"] is None:
                raise FileNotFoundError(
                    f"{cache_path}: {reason}; reference images to rebuild it are missing: {cfg['paths']['reference_dir']}"
                )
            print(f"[cache] {cache_path}: {reason}; rebuilding.", flush=True)
        if metadata["data"] is None:
            raise FileNotFoundError(f"Reference images not found: {cfg['paths']['reference_dir']}")
        use_cache = False
    else:
        metadata = nn_bank_signature(prep_cfg, model_cfg) if uses_geometric_alignment(prep_cfg) else None

    will_build = not (use_cache and nn_bank_cache_is_valid(cache_path, prep_cfg, model_cfg)) or strict
    t0 = time.perf_counter()
    bank = get_nn_reference(
        cfg["paths"]["reference_dir"],
        str(cache_path),
        extractor=extractor,
        kernel_size=prep["kernel_size"],
        bg_threshold=prep["bg_threshold"],
        bg_mode=prep["bg_mode"],
        use_clahe=prep["use_clahe"],
        target_size=prep["target_size"],
        max_patches=model_cfg.get("max_patches", 15000),
        use_cache=use_cache,
        align_rotation=prep["align_rotation"],
        strip_half_height_ratio=prep["strip_half_height_ratio"],
        bank_seed=model_cfg.get("bank_seed", 42),
        metadata=metadata,
        centering=prep.get("centering", "centroid"),
    )
    info.update(
        cache_built=will_build,
        build_s=time.perf_counter() - t0 if will_build else None,
        cache_status=("built (strict)" if strict else "legacy: built") if will_build else "legacy: existing file used",
    )
    if not strict:
        info.setdefault("data", data_fingerprint(cfg["paths"]["reference_dir"]))
        info.setdefault("weights", weights_fingerprint(extractor))
    return bank


def reference_cache_status(cfg: dict, extractor: ResNetPatchFeatureExtractor | None = None) -> tuple[bool, str]:
    """Is the config's reference cache usable as it stands? (used by the HMI before loading)"""
    cache_path = Path(cfg["paths"]["reference_cache"])
    if not cache_path.exists():
        return False, "missing"
    is_nn = cfg.get("model", {}).get("type") == "nn_resnet"
    if cache_policy(cfg) != "strict":
        if is_nn:
            ok = nn_bank_cache_is_valid(cache_path, cfg["preprocessing"], cfg.get("model", {}))
            return ok, "legacy" if ok else "legacy: v2.1 signature mismatch"
        return True, "legacy"
    if is_nn:
        if extractor is None:
            raise ValueError("A strict hybrid-track cache needs the feature extractor to verify its weights")
        expected = nn_strict_signature(cfg, extractor)
    else:
        expected = cv_signature(cv_preprocess_kwargs(cfg["preprocessing"]), data_fingerprint(cfg["paths"]["reference_dir"]))
    return compare(read_signature(cache_path), expected)


def _scale_boxes(
    boxes: list[tuple[int, int, int, int]],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Rescale (x, y, w, h) boxes from preprocessed size back to original image size."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    scale_x = dst_w / float(src_w)
    scale_y = dst_h / float(src_h)
    return [
        (
            int(round(x * scale_x)),
            int(round(y * scale_y)),
            int(round(w * scale_x)),
            int(round(h * scale_y)),
        )
        for (x, y, w, h) in boxes
    ]


COORD_VERSIONS = ("v2", "v3")


def check_calibrated(cfg: dict, config_path: str) -> None:
    """Refuse a config whose thresholds are still waiting for calibration (QC-003 stage 2)."""
    insp = cfg.get("inspection", {})
    is_nn = cfg.get("model", {}).get("type", "statistical_cv").lower() == "nn_resnet"
    keys = ["anomaly_threshold"] if is_nn else ["std_multiplier", "min_abs_diff"]
    missing = [k for k in keys if insp.get(k) is None]
    if cfg.get("status") == "pending_calibration" or missing:
        raise ValueError(
            f"{config_path} is pending calibration (missing: {missing or 'status'}); "
            f"run `python -m src.calibrate --config {config_path}` and fill in the reported values"
        )


class Inspector:
    """One config's reference, loaded once, and the per-image inspection used by both the
    benchmark (run_pipeline) and the Streamlit HMI, so the two cannot drift apart.

    inspect() returns the raw decision (`status`, from the config threshold or an override),
    boxes / mask / heatmap in original-image coordinates (coords "v2" or "v3"), and, with
    with_ood=True, the HMI's out-of-distribution verdict (`hmi_status`).
    """

    def __init__(self, cfg: dict, extractor: ResNetPatchFeatureExtractor | None = None,
                 device: str | None = None, info: dict | None = None, use_cache: bool = True) -> None:
        self.cfg = cfg
        self.info = info if info is not None else {}
        model_cfg = cfg.get("model", {})
        self.model_type = model_cfg.get("type", "statistical_cv").lower()
        self.prep_cfg = cfg["preprocessing"]
        self.insp_cfg = cfg["inspection"]
        self.is_nn = self.model_type == "nn_resnet"
        self.geometric = self.is_nn and uses_geometric_alignment(self.prep_cfg)
        t0 = time.perf_counter()
        if self.is_nn:
            self.target_wh = tuple(self.prep_cfg.get("target_size", [224, 224]))
            self.extractor = extractor or ResNetPatchFeatureExtractor(device=device or model_cfg.get("device"))
            self.memory_bank = get_nn_reference_from_config(cfg, self.extractor, use_cache=use_cache, info=self.info)
            self.limits = ood_limits(cfg, DEFAULT_OOD_NN)
            self.base_thresh = float(self.insp_cfg.get("anomaly_threshold", 0.50))  # the HMI's OOD reference
        else:
            self.extractor = None
            self.color_space = self.prep_cfg.get("color_space", "gray")
            self.mean_img, self.std_img = get_statistical_reference_from_config(cfg, use_cache=use_cache, info=self.info)
            self.ref_h, self.ref_w = self.mean_img.shape[:2]
            self.limits = ood_limits(cfg, DEFAULT_OOD_CV)
            self.info["device"] = "cpu"
        self.reference_ms = (time.perf_counter() - t0) * 1000.0

    def _cv_diff(self, processed: np.ndarray) -> np.ndarray:
        """Per-pixel mean LAB deviation from the reference mean, at the reference resolution."""
        proc_ref = processed
        if processed.shape[:2] != (self.ref_h, self.ref_w):
            proc_ref = cv2.resize(processed, (self.ref_w, self.ref_h), interpolation=cv2.INTER_AREA)
        return cv_diff_map(proc_ref, self.mean_img)

    def inspect(self, image: np.ndarray, coords: str = "v3", threshold: float | None = None,
                with_ood: bool = True, with_maps: bool = False, with_score: bool = True) -> dict:
        """threshold overrides anomaly_threshold (hybrid) or std_multiplier (classical) for the
        decision only; the OOD rule always uses the config value. with_maps adds the classical
        track's deviation map in original coordinates (the HMI heatmap). with_score=False skips
        the classical track's threshold-free score (benchmark AUROC), which the HMI does not show."""
        if coords not in COORD_VERSIONS:
            raise ValueError(f"coords must be one of {COORD_VERSIONS}, got {coords!r}")
        exact = coords == "v3"
        insp_cfg, prep_cfg = self.insp_cfg, self.prep_cfg
        orig_h, orig_w = image.shape[:2]
        t_start = time.perf_counter()
        max_score = None
        if self.is_nn:
            # Same output as the v2 preprocess_image call; also returns the transform
            processed, transform = prepare_nn_input(image, prep_cfg)
            nn_out = detect_nn_defects(
                processed,
                memory_bank=self.memory_bank,
                extractor=self.extractor,
                anomaly_threshold=insp_cfg.get("anomaly_threshold", 0.45) if threshold is None else threshold,
                min_defect_area_px=insp_cfg.get("min_defect_area_px", 120),
                morph_kernel_size=insp_cfg.get("morph_kernel_size", 5),
            )
            is_defective = nn_out["label"] == "FAIL"
            max_score = nn_out["max_score"]
            if self.geometric or exact:
                # Invert the stored affine transform (shift/rotation/flip/strip crop + resize)
                boxes = boxes_to_original(
                    nn_out["binary_mask"], transform, (orig_w, orig_h),
                    insp_cfg.get("min_defect_area_px", 120),
                )
                full_mask = warp_to_original(
                    nn_out["binary_mask"], transform, (orig_w, orig_h), cv2.INTER_NEAREST
                )
                heatmap = warp_to_original(
                    nn_out["heatmap"], transform, (orig_w, orig_h), cv2.INTER_LINEAR
                )
            else:
                boxes = _scale_boxes(nn_out["boxes"], self.target_wh, (orig_w, orig_h))
                full_mask = cv2.resize(
                    nn_out["binary_mask"], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                heatmap = cv2.resize(
                    nn_out["heatmap"], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                )
        else:
            processed, transform = preprocess_with_transform(
                image,
                kernel_size=prep_cfg["blur_kernel_size"],
                bg_threshold=prep_cfg["bg_threshold"],
                color_space=self.color_space,
                bg_mode=prep_cfg.get("bg_mode", "auto"),
                use_clahe=prep_cfg.get("use_clahe", False),
                **_centering_kwarg(prep_cfg),
            )
            is_defective, boxes = detect_defects(
                processed,
                self.mean_img,
                self.std_img,
                insp_cfg["std_multiplier"] if threshold is None else threshold,
                insp_cfg["min_abs_diff"],
                insp_cfg["min_defect_area_px"],
            )
            if exact:
                boxes = map_boxes_to_original(boxes, transform, (orig_w, orig_h))
            # Reconstruct binary mask from boxes for unified pixel-level IoU evaluation
            full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for x, y, w, h in boxes:
                full_mask[y : y + h, x : x + w] = 255
            heatmap = None
        latency_ms = (time.perf_counter() - t_start) * 1000.0
        status = "FAIL" if is_defective else "PASS"
        out = {
            "status": status,
            "boxes": boxes,
            "binary_mask": full_mask,
            "heatmap": heatmap,
            "max_score": max_score,
            "latency_ms": latency_ms,
            "coords": coords,
        }
        if with_ood:
            # HMI out-of-distribution rule (src.ood), evaluated in processed space
            t_ood = time.perf_counter()
            if self.is_nn:
                ood_stats = nn_ood_stats(nn_out["heatmap"], processed, max_score, self.base_thresh)
                invalid = nn_is_ood(ood_stats, self.limits)
            else:
                diff = self._cv_diff(processed)
                ood_stats = cv_ood_stats_from_diff(diff, (orig_w, orig_h), (self.ref_w, self.ref_h))
                invalid = cv_is_ood(ood_stats, self.limits)
            out.update(hmi_status="INVALID" if invalid else status, ood=ood_stats,
                       ood_ms=(time.perf_counter() - t_ood) * 1000.0)
            if self.is_nn:
                out["score"] = max_score
            elif with_score:
                out["score"] = defect_score(processed, self.mean_img, self.std_img, insp_cfg["min_abs_diff"])
            else:
                out["score"] = None
        if with_maps and not self.is_nn:
            diff = diff if with_ood else self._cv_diff(processed)
            out["max_diff"] = float(np.max(diff))
            if diff.shape[:2] != processed.shape[:2]:
                diff = cv2.resize(diff, (processed.shape[1], processed.shape[0]), interpolation=cv2.INTER_LINEAR)
            diff_norm = np.clip(diff / 60.0, 0.0, 1.0).astype(np.float32)
            if exact:
                out["heatmap"] = warp_to_original(diff_norm, transform, (orig_w, orig_h), cv2.INTER_LINEAR)
            else:
                out["heatmap"] = cv2.resize(diff_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return out


def run_pipeline(
    config_path: str = "configs/default.yaml",
    input_dir_override: str | None = None,
    save_outputs: bool = True,
    return_details: bool = False,
    device: str | None = None,
    coords: str = "v2",
    cache_dir: str | None = None,
    run_info: dict | None = None,
) -> dict:
    """Run one config over a folder of images.

    coords: "v2" keeps the original coordinate handling, which the published benchmark
            numbers were computed with; "v3" maps every mask, box and heatmap back to the
            original image with the exact preprocessing transform (QC-003, K4). Results of
            the two versions must not be mixed.
    device: overrides model.device for the hybrid track ("cpu", "cuda").
    cache_dir: read/write the reference cache in this folder instead of the config's path.
    run_info: optional dict, filled with reference-cache provenance and build time.
    Details per image (return_details=True) add, without changing `status`: `hmi_status`
    (PASS/FAIL, or INVALID when the HMI's out-of-distribution rule rejects the image),
    `ood`, a threshold-free `score`, and read / OOD / end-to-end times.
    """
    if coords not in COORD_VERSIONS:
        raise ValueError(f"coords must be one of {COORD_VERSIONS}, got {coords!r}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    check_calibrated(cfg, config_path)
    if cache_dir is not None:
        cfg["paths"]["reference_cache"] = str(Path(cache_dir) / Path(cfg["paths"]["reference_cache"]).name)

    info = run_info if run_info is not None else {}
    info["coords"] = coords
    inspector = Inspector(cfg, device=device, info=info)

    target_dir = input_dir_override or cfg["paths"]["input_dir"]
    out_dir = Path(cfg["paths"]["output_dir"])
    results = {}
    detailed_results = {}
    report_rows = []

    for filename, image, read_ms in load_images_timed(target_dir):
        res = inspector.inspect(image, coords=coords, with_ood=return_details)
        status, boxes, latency_ms = res["status"], res["boxes"], res["latency_ms"]
        is_defective = status == "FAIL"
        results[filename] = status

        if return_details:
            detailed_results[filename] = {
                "status": status,
                "hmi_status": res["hmi_status"],
                "boxes": boxes,
                "binary_mask": res["binary_mask"],
                "heatmap": res["heatmap"],
                "max_score": res["max_score"],
                "score": res["score"],
                "ood": res["ood"],
                "latency_ms": latency_ms,
                "read_ms": read_ms,
                "ood_ms": res["ood_ms"],
                "e2e_ms": read_ms + latency_ms + res["ood_ms"],
                "coords": coords,
            }

        total_box_area = sum(w * h for (_, _, w, h) in boxes)
        report_rows.append(
            {
                "filename": filename,
                "status": status,
                "defect_count": len(boxes),
                "total_bbox_area_px": total_box_area,
                "bounding_boxes": str(boxes),
                "latency_ms": round(latency_ms, 2),
            }
        )

        if save_outputs:
            annotate_and_save(image, boxes, is_defective, out_dir / filename)

    if save_outputs:
        report_path = Path(cfg["paths"]["report_csv"])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "filename",
                    "status",
                    "defect_count",
                    "total_bbox_area_px",
                    "bounding_boxes",
                    "latency_ms",
                ],
            )
            writer.writeheader()
            writer.writerows(report_rows)

    return detailed_results if return_details else results
