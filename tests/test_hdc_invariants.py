"""Peer-Review Audit Checklist verification tests for 10,000-bit HDC Robotics.

Verifies:
  1. Bit dimensionality integrity & pseudo-orthogonality (d_H ≈ 0.500 ± 0.005)
  2. Strict XOR binding invertibility (v_bound ^ v_role == v_val)
  3. Temporal non-commutativity (sequence A -> B orthogonal to B -> A)
  4. First-class absence detection & reflex safety actuation on payload drop
  5. Deterministic replay across independent supervisor runs
"""

from __future__ import annotations

import statistics
import unittest
import numpy as np

from hdc_robotics.algebra import HDCAlgebra
from hdc_robotics.detector import PayloadDropSupervisor


class TestHDCInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.hdc = HDCAlgebra(dim=10000, seed=2026)

    def test_pseudo_orthogonality(self) -> None:
        """Codebook basis vectors must exhibit d_H = 0.50 ± 0.005 on average."""
        vectors = [self.hdc.generate_basis_vector() for _ in range(25)]
        distances = [
            self.hdc.hamming_distance(vectors[i], vectors[j])
            for i in range(len(vectors))
            for j in range(i + 1, len(vectors))
        ]
        mean_d = statistics.mean(distances)
        self.assertGreaterEqual(mean_d, 0.495)
        self.assertLessEqual(mean_d, 0.505)

    def test_xor_binding_strict_invertibility(self) -> None:
        """Role unwinding (v_bound ^ v_role) must recover v_val with zero bit loss."""
        v_role = self.hdc.generate_basis_vector()
        v_val = self.hdc.generate_basis_vector()
        v_bound = self.hdc.bind(v_role, v_val)
        v_recovered = self.hdc.bind(v_bound, v_role)
        self.assertTrue(np.array_equal(v_recovered, v_val))
        self.assertEqual(self.hdc.hamming_distance(v_recovered, v_val), 0.0)

    def test_temporal_non_commutativity(self) -> None:
        """Cyclic bit permutation must make A -> B orthogonal to B -> A."""
        v_a = self.hdc.generate_basis_vector()
        v_b = self.hdc.generate_basis_vector()
        seq_ab = self.hdc.bind(self.hdc.permute(v_a, 1), v_b)
        seq_ba = self.hdc.bind(self.hdc.permute(v_b, 1), v_a)
        dist = self.hdc.hamming_distance(seq_ab, seq_ba)
        self.assertGreater(dist, 0.47)
        self.assertLess(dist, 0.53)

    def test_payload_drop_absence_detection(self) -> None:
        """Nominal loaded trajectory stays safe; sudden torque absence trips safety stop."""
        sup = PayloadDropSupervisor(dim=10000, seed=2026)
        dt = 0.001
        velocity = 0.0

        # Nominal phase
        for step in range(15):
            velocity += 3.5 * dt
            res = sup.step(effort=40.0, velocity=velocity, timestamp=step * dt)
            self.assertFalse(res.payload_drop)

        # Payload detachment phase
        triggered = False
        absence_vec = None
        for step in range(15, 25):
            velocity += 8.5 * dt
            res = sup.step(effort=-30.0, velocity=velocity, timestamp=step * dt)
            if res.payload_drop:
                triggered = True
                absence_vec = res.absence_vector
                break

        self.assertTrue(triggered, "Expected payload drop absence anomaly to trigger.")
        self.assertIsNotNone(absence_vec)
        self.assertEqual(len(absence_vec), 10000 // 8)

    def test_deterministic_replay(self) -> None:
        """Identical telemetry sequences must produce bit-identical results."""
        telemetry = [(40.0, 0.0035 * i, i * 0.001) for i in range(12)] + [
            (-30.0, 0.042 + 0.0085 * i, (12 + i) * 0.001) for i in range(10)
        ]

        sup_a = PayloadDropSupervisor(dim=10000, seed=2026)
        sup_b = PayloadDropSupervisor(dim=10000, seed=2026)

        for effort, vel, ts in telemetry:
            res_a = sup_a.step(effort, vel, ts)
            res_b = sup_b.step(effort, vel, ts)
            self.assertEqual(res_a.ready, res_b.ready)
            self.assertEqual(res_a.payload_drop, res_b.payload_drop)
            self.assertEqual(res_a.hamming_distance, res_b.hamming_distance)
            if res_a.absence_vector is not None:
                self.assertTrue(
                    np.array_equal(res_a.absence_vector, res_b.absence_vector)
                )


if __name__ == "__main__":
    unittest.main()
