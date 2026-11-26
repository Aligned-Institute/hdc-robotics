"""Deterministic 10,000-bit Hyperdimensional Computing (HDC) primitives for robotics safety."""

from .algebra import HDCAlgebra
from .detector import DetectorResult, PayloadDropSupervisor

__all__ = [
    "HDCAlgebra",
    "DetectorResult",
    "PayloadDropSupervisor",
]
