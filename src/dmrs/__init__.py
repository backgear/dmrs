"""Reconstruct partly covered ECC200 symbols; NumPy is the reference backend."""

from .generic import Candidates, Spec, read_seen, reconstruct, spec

__all__ = ["BorderReport", "Candidates", "Place", "Reading", "Spec", "locate", "read_seen", "reconstruct", "spec"]


def __getattr__(name):
    # The photo-to-reading helpers need OpenCV; load them only when asked for.
    if name in ("BorderReport", "Place", "Reading", "locate"):
        from . import place

        return getattr(place, name)
    raise AttributeError(f"module 'dmrs' has no attribute {name!r}")
