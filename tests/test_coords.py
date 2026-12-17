"""QC-003 K4: exact inverse mapping used by coordinate version v3."""
import numpy as np

from src.geometry import map_boxes_to_original
from src.preprocessing import preprocess_with_transform


def test_identity_and_pure_scale():
    eye = np.eye(3)[:2]
    assert map_boxes_to_original([(10, 20, 5, 7)], eye, (100, 100)) == [(10, 20, 5, 7)]
    scale = np.array([[0.5, 0, -0.25], [0, 0.5, -0.25]])  # 200x200 -> 100x100 (cv2.resize convention)
    assert map_boxes_to_original([(10, 20, 5, 7)], scale, (200, 200)) == [(20, 40, 10, 14)]


def test_centroid_shift_is_undone():
    img = np.full((100, 120, 3), 230, np.uint8)
    img[10:30, 15:45] = 20  # object up-left of centre
    _, transform = preprocess_with_transform(img, color_space="lab", centering="centroid")
    dx, dy = transform[0, 2], transform[1, 2]
    assert dx > 0 and dy > 0
    # the object's box in processed (shifted) space maps back onto its original location
    x, y = int(round(15 + dx)), int(round(10 + dy))
    (bx, by, bw, bh), = map_boxes_to_original([(x, y, 30, 20)], transform, (120, 100))
    assert abs(bx - 15) <= 1 and abs(by - 10) <= 1 and abs(bw - 30) <= 1 and abs(bh - 20) <= 1


def test_boxes_are_clipped_to_the_image():
    # processed x = original x + 50, so a box at processed x 0..10 lies left of the original image
    (x, y, w, h), = map_boxes_to_original([(0, 0, 10, 10)], np.array([[1.0, 0, 50], [0, 1.0, 0]]), (40, 40))
    assert x == 0 and w >= 1 and x + w <= 40
