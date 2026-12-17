"""QC-003 K6: streaming CV reference equals the np.stack reference within tolerance."""
import cv2
import numpy as np

from src.pipeline import compute_statistical_reference_streaming, get_statistical_reference


def test_streaming_matches_stack(tmp_path):
    ref = tmp_path / "good"
    ref.mkdir()
    rng = np.random.default_rng(7)
    base = np.full((96, 96, 3), 210, np.uint8)
    cv2.circle(base, (48, 48), 25, (40, 70, 110), -1)
    for i in range(12):
        noisy = np.clip(base.astype(int) + rng.integers(-25, 26, base.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(ref / f"{i:03d}.png"), noisy)
    kw = {"kernel_size": 9, "bg_threshold": 210, "color_space": "lab", "bg_mode": "auto", "use_clahe": False}
    mean_s, std_s, n = compute_statistical_reference_streaming(str(ref), kw)
    mean_l, std_l = get_statistical_reference(str(ref), str(tmp_path / "legacy.npz"), 9, 210, color_space="lab")
    assert n == 12 and mean_s.dtype == np.float32 and std_s.dtype == np.float32
    assert mean_s.shape == mean_l.shape
    assert np.max(np.abs(mean_s - mean_l)) < 1e-3
    assert np.max(np.abs(std_s - std_l)) < 1e-3


def test_streaming_rejects_mixed_sizes(tmp_path):
    ref = tmp_path / "good"
    ref.mkdir()
    cv2.imwrite(str(ref / "a.png"), np.zeros((32, 32, 3), np.uint8))
    cv2.imwrite(str(ref / "b.png"), np.zeros((40, 32, 3), np.uint8))
    try:
        compute_statistical_reference_streaming(str(ref), {"kernel_size": 3, "color_space": "lab"})
    except ValueError as exc:
        assert "shape" in str(exc)
    else:
        raise AssertionError("mixed image sizes must be rejected")
