"""Image helpers for the station GUI (no ROS, no Qt)."""
import cv2
import numpy as np

DEPTH_RANGE_MM = (250, 1500)


def colorize_depth(depth_mm, range_mm=DEPTH_RANGE_MM):
    """uint16 depth (mm, 0 = no depth) -> (H, W, 3) RGB uint8, TURBO with near = red, far = blue, no depth = black."""
    d = np.asarray(depth_mm)
    lo, hi = range_mm
    x = np.clip((hi - d.astype(np.float32)) / float(hi - lo), 0.0, 1.0)
    img = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img[d == 0] = 0
    return img
