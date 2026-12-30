"""Turn a hand-drawn image into something that looks like an MNIST digit.

MNIST digits are white on black, scaled to fit a 20x20 box, and centered
by their center of mass inside a 28x28 image. A raw drawing is none of
those things, so feeding it straight to the model gives poor results.
"""
import numpy as np
from PIL import Image


def to_mnist(gray):
    """gray: 2D array of any size, values 0-255. Returns 28x28 floats in [0, 1], or None if empty."""
    gray = np.asarray(gray, dtype=np.float32)

    # Dark digit on light paper -> flip to white digit on black
    if gray.mean() > 127:
        gray = 255.0 - gray

    # Crop to the bounding box of the ink
    ys, xs = np.where(gray > 30)
    if len(xs) == 0:
        return None
    gray = gray[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # Scale so the longest side is 20 px, keeping the aspect ratio
    h, w = gray.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    small = Image.fromarray(gray.astype(np.uint8)).resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Paste into the middle of a 28x28 canvas
    out = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    out[top:top + new_h, left:left + new_w] = np.asarray(small, dtype=np.float32)

    # Shift so the center of mass sits at the image center (MNIST convention)
    total = out.sum()
    if total > 0:
        cy = (out.sum(axis=1) * np.arange(28)).sum() / total
        cx = (out.sum(axis=0) * np.arange(28)).sum() / total
        out = np.roll(out, (int(round(13.5 - cy)), int(round(13.5 - cx))), axis=(0, 1))

    return out / 255.0