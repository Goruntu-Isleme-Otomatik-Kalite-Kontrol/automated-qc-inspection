"""Map results computed on a preprocessed image back to the original image.

preprocess_with_transform() returns a 2x3 affine matrix M that maps original pixel
coordinates to processed-image coordinates. These helpers apply its inverse so heatmaps,
binary masks and bounding boxes line up with the original input image.
"""
import cv2
import numpy as np

# Offsets from a pixel centre to its four corners: a contour pixel covers +/- 0.5 px
_PIXEL_CORNERS = np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]])


def warp_to_original(
    processed_map: np.ndarray,
    transform: np.ndarray,
    orig_size: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """Resample a processed-space map (heatmap or mask) onto the original image grid.

    orig_size is (width, height). Pixels that fall outside the processed image
    (e.g. outside a cropped strip) become 0.
    """
    return cv2.warpAffine(
        processed_map,
        np.asarray(transform, dtype=np.float64),
        orig_size,
        flags=interpolation | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def map_points_to_original(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Map (N, 2) processed-space (x, y) points to original-image coordinates."""
    inverse = cv2.invertAffineTransform(np.asarray(transform, dtype=np.float64))
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.transform(pts, inverse).reshape(-1, 2)


def map_points_to_processed(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Map (N, 2) original-image (x, y) points to processed-space coordinates."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.transform(pts, np.asarray(transform, dtype=np.float64)).reshape(-1, 2)


def boxes_to_original(
    binary_mask: np.ndarray,
    transform: np.ndarray,
    orig_size: tuple[int, int],
    min_defect_area_px: float,
) -> list[tuple[int, int, int, int]]:
    """Axis-aligned (x, y, w, h) boxes in the original image for each kept defect region.

    Uses the same contour retrieval and area rule as detect_nn_defects, so there is exactly
    one box per detected region. Each contour pixel is mapped with its four corners, so the
    box covers the whole region even when the transform rotates it.
    """
    orig_w, orig_h = orig_size
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < min_defect_area_px:
            continue
        corners = (cnt.reshape(-1, 1, 2).astype(np.float64) + _PIXEL_CORNERS).reshape(-1, 2)
        pts = map_points_to_original(corners, transform)
        x0 = int(np.clip(np.floor(pts[:, 0].min()), 0, orig_w - 1))
        y0 = int(np.clip(np.floor(pts[:, 1].min()), 0, orig_h - 1))
        x1 = int(np.clip(np.ceil(pts[:, 0].max()), x0 + 1, orig_w))
        y1 = int(np.clip(np.ceil(pts[:, 1].max()), y0 + 1, orig_h))
        boxes.append((x0, y0, x1 - x0, y1 - y0))
    return boxes


def map_boxes_to_original(
    boxes: list[tuple[int, int, int, int]],
    transform: np.ndarray,
    orig_size: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Map (x, y, w, h) boxes given in processed space to the original image (pixel edges mapped)."""
    orig_w, orig_h = orig_size
    out = []
    for x, y, w, h in boxes:
        corners = np.array([[x - 0.5, y - 0.5], [x + w - 0.5, y - 0.5], [x - 0.5, y + h - 0.5], [x + w - 0.5, y + h - 0.5]])
        pts = map_points_to_original(corners, transform) + 0.5
        x0 = int(np.clip(np.floor(pts[:, 0].min()), 0, orig_w - 1))
        y0 = int(np.clip(np.floor(pts[:, 1].min()), 0, orig_h - 1))
        x1 = int(np.clip(np.ceil(pts[:, 0].max()), x0 + 1, orig_w))
        y1 = int(np.clip(np.ceil(pts[:, 1].max()), y0 + 1, orig_h))
        out.append((x0, y0, x1 - x0, y1 - y0))
    return out
