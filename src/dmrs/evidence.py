"""Score signed module evidence: positive black, negative white, zero neutral."""

import numpy as np

# Inherited demo calibration; revisit with real photos.
P_BLACK_IF_WHITE = 0.08
P_WHITE_IF_BLACK = 0.03
_BITS = ((np.arange(256)[:, None] >> (7 - np.arange(8))[None, :]) & 1).astype(float)


def from_probability(p_black):
    """Convert finite P(black) samples through the inherited channel model.

    This is an input adapter, not the internal view format. A probability of 0.5
    maps to zero; the asymmetric channel gives different endpoint strengths.
    Set unobserved samples to zero after conversion. No NaN sentinel is accepted.
    """
    q = np.asarray(p_black, dtype=float)
    if not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("probabilities must be finite and in [0, 1]")
    one = q * (1 - P_WHITE_IF_BLACK) + (1 - q) * P_WHITE_IF_BLACK
    zero = q * P_BLACK_IF_WHITE + (1 - q) * (1 - P_BLACK_IF_WHITE)
    return np.clip(np.log(one) - np.log(zero), -20.0, 20.0)


def validate(view):
    """Reject nonfinite evidence rather than silently hiding a corrupt input."""
    y = np.asarray(view, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("module evidence must be finite; use zero for no contribution")
    return y


def log_scores(view):
    """Return (if black, if white) log evidence against chance, in nats.

    Both are exactly zero at neutral evidence. Softplus avoids overflow for
    large finite inputs. Their difference is the input log-odds.
    """
    y = validate(view)
    return np.log(2.0) - np.logaddexp(0.0, -y), np.log(2.0) - np.logaddexp(0.0, y)


def border_score(view, *, left_bar=True):
    """Score a 10x10 border, optionally ignoring a thin left bar."""
    from .border import border

    return border(10, left_bar).score(view)
