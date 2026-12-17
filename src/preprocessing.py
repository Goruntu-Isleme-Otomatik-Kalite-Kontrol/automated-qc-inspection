import cv2
import numpy as np


def _segment_silhouette(
    blurred_gray: np.ndarray,
    bg_mode: str = "auto",
    bg_threshold: int = 210,
) -> np.ndarray:
    """Segment the foreground object from either bright or dark backgrounds."""
    if bg_mode.lower() == "fixed":
        _, silhouette = cv2.threshold(
            blurred_gray, bg_threshold, 255, cv2.THRESH_BINARY_INV
        )
        return silhouette

    # Sample a 15-pixel border frame to detect whether background is light or dark
    h, w = blurred_gray.shape
    border = max(5, min(15, h // 20, w // 20))
    border_pixels = np.concatenate(
        [
            blurred_gray[:border, :].ravel(),
            blurred_gray[-border:, :].ravel(),
            blurred_gray[:, :border].ravel(),
            blurred_gray[:, -border:].ravel(),
        ]
    )
    is_light_bg = float(np.mean(border_pixels)) > 127.0

    thresh_type = (
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        if is_light_bg
        else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    _, silhouette = cv2.threshold(blurred_gray, 0, 255, thresh_type)
    return silhouette


def _apply_clahe_bgr(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Balance harsh specular glare while preserving natural color channels."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _as_3x3(matrix: np.ndarray) -> np.ndarray:
    """Lift a 2x3 affine matrix to homogeneous 3x3 form (float64) for composition."""
    return np.vstack([np.asarray(matrix, dtype=np.float64), [0.0, 0.0, 1.0]])


def _resize_affine(src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    """Pixel-centre mapping used by cv2.resize: x_dst = (x_src + 0.5) * scale - 0.5."""
    sx = dst_wh[0] / float(src_wh[0])
    sy = dst_wh[1] / float(src_wh[1])
    return np.array([[sx, 0.0, 0.5 * sx - 0.5], [0.0, sy, 0.5 * sy - 0.5], [0.0, 0.0, 1.0]])


def _major_axis_angle_deg(moments: dict) -> float:
    """Orientation of the silhouette's major axis from its second-order central moments."""
    return float(0.5 * np.degrees(np.arctan2(2.0 * moments["mu11"], moments["mu20"] - moments["mu02"])))


def preprocess_with_transform(
    image: np.ndarray,
    kernel_size: int = 9,
    bg_threshold: int = 210,
    color_space: str = "gray",
    bg_mode: str = "auto",
    use_clahe: bool = False,
    target_size: tuple[int, int] | None = None,
    align_rotation: bool = False,
    strip_half_height_ratio: float | None = None,
    centering: str = "centroid",
) -> tuple[np.ndarray, np.ndarray]:
    """Preprocess an image and return it together with its geometric transform.

    Returns (processed, M). M is a 2x3 float64 affine matrix that maps original pixel
    coordinates (x, y) to processed-image coordinates. A map computed on the processed
    image is brought back to the original image with
    cv2.warpAffine(map, M, (orig_w, orig_h), flags=interp | cv2.WARP_INVERSE_MAP).

    align_rotation and strip_half_height_ratio are off by default; with both off the
    output is identical to the v2 behaviour (centroid shift + optional resize).
    v2.1 (hybrid track only): align_rotation rotates the silhouette's major axis onto the
    x axis and puts its heavier end on the left; strip_half_height_ratio then keeps a
    horizontal band of +/- ratio * image height around the centre before resizing.

    centering="centroid" (default) moves the object silhouette's centroid to the image
    centre. centering="none" skips segmentation and shifting (texture categories, where the
    whole frame is the surface and a centroid has no meaning): the transform is then the
    resize alone.
    """
    space = color_space.lower()
    centering = centering.lower()
    if centering not in ("centroid", "none"):
        raise ValueError(f"centering must be 'centroid' or 'none', got {centering!r}")
    if centering == "none" and align_rotation:
        raise ValueError("align_rotation requires centering='centroid'")
    if strip_half_height_ratio is not None and not align_rotation:
        raise ValueError("strip_half_height_ratio requires align_rotation=True")
    if align_rotation and space != "rgb":
        raise ValueError("align_rotation is only supported for color_space='rgb' (hybrid track)")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred_gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)

    if centering == "none":
        return _preprocess_uncentered(image, blurred_gray, kernel_size, space, use_clahe, target_size)

    # 1. Segment object silhouette (auto-handles bright bottle & dark metal_nut/hazelnut)
    silhouette = _segment_silhouette(
        blurred_gray, bg_mode=bg_mode, bg_threshold=bg_threshold
    )
    moments = cv2.moments(silhouette)
    h, w = gray.shape

    if align_rotation:
        return _preprocess_rotation_strip(
            image, moments, kernel_size, bg_threshold, bg_mode, use_clahe,
            target_size, strip_half_height_ratio,
        )

    # ---- v2 path (unchanged behaviour) ----
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        dx = (w / 2.0) - cx
        dy = (h / 2.0) - cy
    else:
        dx, dy = 0.0, 0.0

    shift_matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    transform = _as_3x3(shift_matrix)

    # 2. Shift & convert to target color space
    if space == "rgb":
        # Keep fine surface textures sharp for ResNet-18 (only blur was used for centroid)
        working_bgr = _apply_clahe_bgr(image) if use_clahe else image
        aligned_bgr = cv2.warpAffine(
            working_bgr, shift_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
        result = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    elif space == "lab":
        working_bgr = _apply_clahe_bgr(image) if use_clahe else image
        blurred_bgr = cv2.GaussianBlur(working_bgr, (kernel_size, kernel_size), 0)
        lab = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2LAB)
        result = cv2.warpAffine(
            lab, shift_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
    else:
        result = cv2.warpAffine(
            blurred_gray, shift_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE
        )

    # 3. Optional standardization resize (e.g., (224, 224) for ResNet-18)
    if target_size is not None:
        result = cv2.resize(result, target_size, interpolation=cv2.INTER_AREA)
        transform = _resize_affine((w, h), target_size) @ transform

    return result, transform[:2]


def _preprocess_uncentered(
    image: np.ndarray,
    blurred_gray: np.ndarray,
    kernel_size: int,
    space: str,
    use_clahe: bool,
    target_size: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Same colour handling as the v2 path, without silhouette segmentation or shifting."""
    h, w = image.shape[:2]
    if space == "rgb":
        working_bgr = _apply_clahe_bgr(image) if use_clahe else image
        result = cv2.cvtColor(working_bgr, cv2.COLOR_BGR2RGB)
    elif space == "lab":
        working_bgr = _apply_clahe_bgr(image) if use_clahe else image
        result = cv2.cvtColor(cv2.GaussianBlur(working_bgr, (kernel_size, kernel_size), 0), cv2.COLOR_BGR2LAB)
    else:
        result = blurred_gray
    transform = np.eye(3)
    if target_size is not None:
        result = cv2.resize(result, tuple(target_size), interpolation=cv2.INTER_AREA)
        transform = _resize_affine((w, h), tuple(target_size)) @ transform
    return result, transform[:2]


def _preprocess_rotation_strip(
    image: np.ndarray,
    moments: dict,
    kernel_size: int,
    bg_threshold: int,
    bg_mode: str,
    use_clahe: bool,
    target_size: tuple[int, int] | None,
    strip_half_height_ratio: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """v2.1 geometry: centroid + major-axis rotation, 180-degree disambiguation, optional strip crop."""
    h, w = image.shape[:2]
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        theta = _major_axis_angle_deg(moments)
    else:
        cx, cy, theta = w / 2.0, h / 2.0, 0.0

    # Rotate about the centroid, then move the centroid to the image centre
    rot_matrix = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    rot_matrix[0, 2] += w / 2 - cx
    rot_matrix[1, 2] += h / 2 - cy
    transform = _as_3x3(rot_matrix)

    aligned_raw = cv2.warpAffine(image, rot_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    aligned = (
        cv2.warpAffine(_apply_clahe_bgr(image), rot_matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if use_clahe
        else aligned_raw
    )

    # The major axis has a 180-degree ambiguity: put the heavier end (e.g. a screw head) on the left
    aligned_gray = cv2.GaussianBlur(cv2.cvtColor(aligned_raw, cv2.COLOR_BGR2GRAY), (kernel_size, kernel_size), 0)
    aligned_sil = _segment_silhouette(aligned_gray, bg_mode=bg_mode, bg_threshold=bg_threshold) > 0
    if aligned_sil[:, w // 2:].sum() > aligned_sil[:, : w // 2].sum():
        aligned = cv2.rotate(aligned, cv2.ROTATE_180)
        flip = np.array([[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0], [0.0, 0.0, 1.0]])
        transform = flip @ transform

    if strip_half_height_ratio is not None:
        half_h = int(round(strip_half_height_ratio * h))
        y0, y1 = max(0, h // 2 - half_h), min(h, h // 2 + half_h)
        aligned = aligned[y0:y1, :]
        transform = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]]) @ transform

    if target_size is not None:
        src_wh = (aligned.shape[1], aligned.shape[0])
        aligned = cv2.resize(aligned, tuple(target_size), interpolation=cv2.INTER_AREA)
        transform = _resize_affine(src_wh, tuple(target_size)) @ transform

    return cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB), transform[:2]


def preprocess_image(
    image: np.ndarray,
    kernel_size: int = 9,
    bg_threshold: int = 210,
    color_space: str = "gray",
    bg_mode: str = "auto",
    use_clahe: bool = False,
    target_size: tuple[int, int] | None = None,
    align_rotation: bool = False,
    strip_half_height_ratio: float | None = None,
    centering: str = "centroid",
) -> np.ndarray:
    """Preprocessed image only; see preprocess_with_transform for the geometric transform."""
    result, _ = preprocess_with_transform(
        image,
        kernel_size=kernel_size,
        bg_threshold=bg_threshold,
        color_space=color_space,
        bg_mode=bg_mode,
        use_clahe=use_clahe,
        target_size=target_size,
        align_rotation=align_rotation,
        strip_half_height_ratio=strip_half_height_ratio,
        centering=centering,
    )
    return result
