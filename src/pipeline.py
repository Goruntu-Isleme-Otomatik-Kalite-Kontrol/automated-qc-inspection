import csv
import time
from pathlib import Path
import cv2
import numpy as np
import yaml
from src.acquisition import load_images
from src.preprocessing import preprocess_image, preprocess_with_transform
from src.inspection import detect_defects
from src.postprocessing import annotate_and_save
from src.geometry import boxes_to_original, warp_to_original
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
        )
        train_rgb.append(processed)

    if not train_rgb:
        raise FileNotFoundError(f"No reference images found in: {ref_dir}")

    memory_bank = build_memory_bank(
        train_rgb, extractor=extractor, max_patches=max_patches, seed=bank_seed
    )
    save_memory_bank(cache_file, memory_bank, metadata=metadata)
    return memory_bank


def get_nn_reference_from_config(
    cfg: dict, extractor: ResNetPatchFeatureExtractor, use_cache: bool = True
) -> np.ndarray:
    """Memory bank for a hybrid-track config (used by the pipeline and the Streamlit HMI)."""
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg.get("model", {})
    prep = nn_preprocess_kwargs(prep_cfg)
    return get_nn_reference(
        cfg["paths"]["reference_dir"],
        cfg["paths"]["reference_cache"],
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
        metadata=nn_bank_signature(prep_cfg, model_cfg) if uses_geometric_alignment(prep_cfg) else None,
    )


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


def run_pipeline(
    config_path: str = "configs/default.yaml",
    input_dir_override: str | None = None,
    save_outputs: bool = True,
    return_details: bool = False,
) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg.get("model", {})
    model_type = model_cfg.get("type", "statistical_cv").lower()
    prep_cfg = cfg["preprocessing"]
    insp_cfg = cfg["inspection"]

    bg_mode = prep_cfg.get("bg_mode", "auto")
    use_clahe = prep_cfg.get("use_clahe", False)

    geometric = model_type == "nn_resnet" and uses_geometric_alignment(prep_cfg)

    if model_type == "nn_resnet":
        target_wh = tuple(prep_cfg.get("target_size", [224, 224]))
        extractor = ResNetPatchFeatureExtractor(device=model_cfg.get("device"))
        memory_bank = get_nn_reference_from_config(cfg, extractor)
    else:
        color_space = prep_cfg.get("color_space", "gray")
        mean_img, std_img = get_statistical_reference(
            cfg["paths"]["reference_dir"],
            cfg["paths"]["reference_cache"],
            prep_cfg["blur_kernel_size"],
            prep_cfg["bg_threshold"],
            color_space=color_space,
            bg_mode=bg_mode,
            use_clahe=use_clahe,
        )

    target_dir = input_dir_override or cfg["paths"]["input_dir"]
    out_dir = Path(cfg["paths"]["output_dir"])
    results = {}
    detailed_results = {}
    report_rows = []

    for filename, image in load_images(target_dir):
        orig_h, orig_w = image.shape[:2]
        t_start = time.perf_counter()

        max_score = None
        if model_type == "nn_resnet":
            if geometric:
                processed, transform = prepare_nn_input(image, prep_cfg)
            else:
                processed = preprocess_image(
                    image,
                    kernel_size=prep_cfg["blur_kernel_size"],
                    bg_threshold=prep_cfg.get("bg_threshold", 210),
                    color_space="rgb",
                    bg_mode=bg_mode,
                    use_clahe=use_clahe,
                    target_size=target_wh,
                )
            nn_out = detect_nn_defects(
                processed,
                memory_bank=memory_bank,
                extractor=extractor,
                anomaly_threshold=insp_cfg.get("anomaly_threshold", 0.45),
                min_defect_area_px=insp_cfg.get("min_defect_area_px", 120),
                morph_kernel_size=insp_cfg.get("morph_kernel_size", 5),
            )
            is_defective = nn_out["label"] == "FAIL"
            max_score = nn_out["max_score"]
            if geometric:
                # v2.1: invert the stored affine transform (rotation, flip, strip crop, resize)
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
                boxes = _scale_boxes(nn_out["boxes"], target_wh, (orig_w, orig_h))
                full_mask = cv2.resize(
                    nn_out["binary_mask"], (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
                )
                heatmap = cv2.resize(
                    nn_out["heatmap"], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                )
        else:
            processed = preprocess_image(
                image,
                kernel_size=prep_cfg["blur_kernel_size"],
                bg_threshold=prep_cfg["bg_threshold"],
                color_space=color_space,
                bg_mode=bg_mode,
                use_clahe=use_clahe,
            )
            is_defective, boxes = detect_defects(
                processed,
                mean_img,
                std_img,
                insp_cfg["std_multiplier"],
                insp_cfg["min_abs_diff"],
                insp_cfg["min_defect_area_px"],
            )
            # Reconstruct binary mask from boxes for unified pixel-level IoU evaluation
            full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            for x, y, w, h in boxes:
                full_mask[y : y + h, x : x + w] = 255
            heatmap = None

        latency_ms = (time.perf_counter() - t_start) * 1000.0
        status = "FAIL" if is_defective else "PASS"
        results[filename] = status

        if return_details:
            detailed_results[filename] = {
                "status": status,
                "boxes": boxes,
                "binary_mask": full_mask,
                "heatmap": heatmap,
                "max_score": max_score,
                "latency_ms": latency_ms,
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