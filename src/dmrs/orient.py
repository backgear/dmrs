"""Estimate how far a photo of a Data Matrix is turned, so the placement search needs no rotation knob.

A symbol's module edges run along two perpendicular directions. Take every pixel's gradient direction t, weight it
by gradient strength, and average the vector (cos 4t, sin 4t): the factor 4 makes a direction and its
perpendicular count as the same vote, and the mean's angle divided by 4 is the turn, modulo 90 degrees.
This is a principal-axis estimate of the edge directions. The obvious alternative, principal axes of the dark
pixels, fails on a symbol because a square has equal variance in every direction.
"""

from __future__ import annotations

import cv2
import numpy as np


def dominant_angle(image: np.ndarray, ignore: np.ndarray | None = None) -> float:
    """Degrees to rotate `image` (BGR or gray) so module edges run along the axes, in [-45, 45).

    `ignore` is an optional boolean mask of pixels to leave out, for example a colored cover whose own
    texture would vote.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    w = np.hypot(gx, gy)
    if ignore is not None:
        w = w * ~ignore
    t = np.arctan2(gy, gx)
    c, s = float((w * np.cos(4 * t)).sum()), float((w * np.sin(4 * t)).sum())
    return float(np.degrees(np.arctan2(s, c) / 4))


def straighten(image: np.ndarray, degrees: float, fill=(235, 235, 235)) -> np.ndarray:
    """Rotate about the image center by `degrees`, filling the corners with paper color."""
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 1.0)
    return cv2.warpAffine(image, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=fill)
