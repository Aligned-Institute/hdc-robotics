"""10,000-bit Hyperdimensional Computing (HDC) algebra primitives.

Implements the invariant-preserving Track B vector substrate:
  1. Structural Role Binding (invertible XOR)
  2. Temporal Permutation (cyclic bit roll)
  3. Holographic Bundling (bitwise majority rule)
  4. Distance Verification (hardware-accelerated POPCNT Hamming distance)
"""

from __future__ import annotations

from typing import Sequence
import numpy as np


class HDCAlgebra:
    """Discrete, deterministic Track B binary vector-symbolic algebra."""

    def __init__(self, dim: int = 10000, seed: int = 42) -> None:
        if dim <= 0 or dim % 8 != 0:
            raise ValueError("Dimensionality `dim` must be a positive multiple of 8.")
        self.dim = dim
        self.byte_dim = dim // 8
        self.rng = np.random.default_rng(seed)

    def generate_basis_vector(self) -> np.ndarray:
        """Generate a pseudo-orthogonal binary hypervector bit-packed as uint8."""
        bits = self.rng.integers(0, 2, size=self.dim, dtype=np.uint8)
        return np.packbits(bits)

    @staticmethod
    def bind(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        """Invertible bitwise XOR role binding: v_bound = v_role ^ v_val."""
        return np.bitwise_xor(v1, v2)

    @staticmethod
    def permute(v: np.ndarray, shift: int = 1) -> np.ndarray:
        """Cyclic temporal bit permutation: Pi^k(v) = roll(v, k)."""
        if shift == 0:
            return v.copy()
        unpacked = np.unpackbits(v)
        rolled = np.roll(unpacked, shift)
        return np.packbits(rolled)

    @staticmethod
    def bundle(vectors: Sequence[np.ndarray]) -> np.ndarray:
        """Holographic bitwise majority-rule bundling over a sequence of vectors."""
        if not vectors:
            raise ValueError("Vector bundle set cannot be empty.")
        if len(vectors) == 1:
            return vectors[0].copy()

        unpacked = np.array([np.unpackbits(v) for v in vectors], dtype=np.int16)
        summed = np.sum(unpacked, axis=0)
        threshold = len(vectors) / 2.0
        bundled_bits = (summed > threshold).astype(np.uint8)
        return np.packbits(bundled_bits)

    @staticmethod
    def hamming_distance(v1: np.ndarray, v2: np.ndarray) -> float:
        """Normalized Hamming distance via native bitwise POPCNT."""
        diff = np.bitwise_xor(v1, v2)
        set_bits = int(np.bitwise_count(diff).sum())
        return float(set_bits) / (len(v1) * 8)
