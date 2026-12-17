"""QC-003: centering='none' (texture categories) and the unchanged default path."""
import cv2
import numpy as np
import pytest

from src.preprocessing import preprocess_image, preprocess_with_transform


def _texture(seed=0, size=(96, 128)):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, (*size, 3), dtype=np.uint8)


def _object():
    img = np.full((120, 160, 3), 220, np.uint8)
    cv2.circle(img, (50, 40), 18, (30, 60, 90), -1)  # off-centre dark object
    return img


@pytest.mark.parametrize("space", ["rgb", "lab", "gray"])
@pytest.mark.parametrize("target", [None, (64, 48)])
def test_none_is_plain_conversion_and_resize(space, target):
    img = _texture()
    out, transform = preprocess_with_transform(img, color_space=space, target_size=target, centering="none")
    if space == "rgb":
        ref = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif space == "lab":
        ref = cv2.cvtColor(cv2.GaussianBlur(img, (9, 9), 0), cv2.COLOR_BGR2LAB)
    else:
        ref = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    if target is not None:
        ref = cv2.resize(ref, target, interpolation=cv2.INTER_AREA)
    assert np.array_equal(out, ref)
    # transform = resize only: no rotation, no shift beyond the pixel-centre convention
    assert transform[0, 1] == 0 and transform[1, 0] == 0
    if target is None:
        assert np.allclose(transform, np.eye(3)[:2])
    else:
        sx, sy = target[0] / img.shape[1], target[1] / img.shape[0]
        assert np.allclose(transform, [[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5]])


def test_none_does_not_move_content_like_centroid_does():
    img = _object()
    centred, m_c = preprocess_with_transform(img, color_space="rgb", centering="centroid")
    plain, m_n = preprocess_with_transform(img, color_space="rgb", centering="none")
    assert np.array_equal(plain, cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    assert not np.array_equal(centred, plain)  # the centroid path shifts the off-centre object
    assert abs(m_c[0, 2]) > 1 and m_n[0, 2] == 0


@pytest.mark.parametrize("space", ["rgb", "lab", "gray"])
def test_default_is_centroid(space):
    img = _object()
    assert np.array_equal(
        preprocess_image(img, color_space=space, target_size=(64, 48)),
        preprocess_image(img, color_space=space, target_size=(64, 48), centering="centroid"),
    )


def test_invalid_combinations():
    img = _object()
    with pytest.raises(ValueError):
        preprocess_with_transform(img, color_space="rgb", centering="none", align_rotation=True)
    with pytest.raises(ValueError):
        preprocess_with_transform(img, color_space="rgb", centering="middle")
