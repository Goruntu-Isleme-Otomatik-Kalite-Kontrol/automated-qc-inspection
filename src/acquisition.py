from pathlib import Path
import cv2

def load_images(input_dir: str):
    folder = Path(input_dir)
    for path in sorted(folder.glob("*.*")):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            img = cv2.imread(str(path))
            if img is not None:
                yield path.name, img


def load_images_timed(input_dir: str):
    """Like load_images, plus the time spent reading and decoding each file (ms)."""
    import time

    folder = Path(input_dir)
    for path in sorted(folder.glob("*.*")):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
            t0 = time.perf_counter()
            img = cv2.imread(str(path))
            read_ms = (time.perf_counter() - t0) * 1000.0
            if img is not None:
                yield path.name, img, read_ms
