"""Pitch and boundary phase from edge projections: the reference for `dmrs.rust.edge_phases`."""

import numpy as np


def edge_phases(wx, wy, x0, y0, pitch, spread=0.06, steps=31):
    """`wx`, `wy`: edge strength summed down columns and across rows of a patch starting at pixel (x0, y0).
    Scan `steps` pitches within `spread` of `pitch` for the strongest periodic fit of both projections.
    -> (pitch, x boundary, y boundary, strength); boundaries are image coordinates modulo one module."""
    wx, wy = np.asarray(wx, float), np.asarray(wy, float)
    if (wx.ndim != 1 or wy.ndim != 1 or not len(wx) or not len(wy)
            or not np.isfinite(wx).all() or not np.isfinite(wy).all() or (wx < 0).any() or (wy < 0).any()):
        raise ValueError("edge weights must be nonempty, finite and nonnegative")
    if not np.isfinite([x0, y0, pitch, spread]).all() or pitch <= 0 or not 0 < spread < 1 or steps < 3:
        raise ValueError("finite origin, positive pitch, 0 < spread < 1 and steps >= 3 required")
    module_px = pitch
    if wx.sum() + wy.sum() == 0:
        return float(module_px), 0.0, 0.0, 0.0
    xs, ys = x0 + np.arange(len(wx), dtype=float), y0 + np.arange(len(wy), dtype=float)
    ms = module_px * np.linspace(1 - spread, 1 + spread, steps)
    P = np.abs((wx * np.exp(2j * np.pi * xs / ms[:, None])).sum(1)) ** 2 + np.abs(
        (wy * np.exp(2j * np.pi * ys / ms[:, None])).sum(1)) ** 2
    k = int(np.argmax(P))
    m = ms[k]
    if 0 < k < steps - 1 and (d := P[k - 1] - 2 * P[k] + P[k + 1]) < 0:
        m += 0.5 * (P[k - 1] - P[k + 1]) / d * (ms[1] - ms[0])
    sx = (wx * np.exp(2j * np.pi * xs / m)).sum()
    sy = (wy * np.exp(2j * np.pi * ys / m)).sum()
    strength = (abs(sx) + abs(sy)) / (wx.sum() + wy.sum() + 1e-9)
    return float(m), float(np.angle(sx) / (2 * np.pi) * m), float(np.angle(sy) / (2 * np.pi) * m), float(strength)
