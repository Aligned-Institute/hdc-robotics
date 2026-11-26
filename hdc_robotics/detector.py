"""Pure-Python deterministic HDC payload-drop reflex supervisor.

Shared core used by both the standalone simulator demo and the ROS 2 supervisory node.
Runs entirely on standard CPUs with zero GPU or cloud dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional
import numpy as np

from .algebra import HDCAlgebra


@dataclass(frozen=True)
class DetectorResult:
    """Structured audit record emitted for each processed telemetry frame."""

    ready: bool
    payload_drop: bool
    hamming_distance: float
    torque_bin: int
    accel_bin: int
    latency_us: float
    absence_vector: Optional[np.ndarray] = None


class PayloadDropSupervisor:
    """Deterministic 10,000-bit HDC causal telemetry monitor for a robotic joint."""

    def __init__(
        self,
        dim: int = 10000,
        seed: int = 2026,
        window_size: int = 5,
        anomaly_threshold: float = 0.42,
        torque_min: float = -50.0,
        torque_max: float = 50.0,
        accel_min: float = -10.0,
        accel_max: float = 10.0,
        num_bins: int = 10,
        nominal_torque_bin: int = 8,
        nominal_accel_bin: int = 6,
        absence_torque_bin_max: int = 2,
    ) -> None:
        self.dim = dim
        self.hdc = HDCAlgebra(dim=dim, seed=seed)
        self.window_size = window_size
        self.anomaly_threshold = anomaly_threshold
        self.t_min = torque_min
        self.t_max = torque_max
        self.a_min = accel_min
        self.a_max = accel_max
        self.num_bins = num_bins
        self.absence_torque_bin_max = absence_torque_bin_max

        # Discrete basis role markers and quantization codebooks
        self.role_torque = self.hdc.generate_basis_vector()
        self.role_accel = self.hdc.generate_basis_vector()
        self.role_absence = self.hdc.generate_basis_vector()

        self.torque_codebook = [
            self.hdc.generate_basis_vector() for _ in range(self.num_bins)
        ]
        self.accel_codebook = [
            self.hdc.generate_basis_vector() for _ in range(self.num_bins)
        ]

        # Calibrate nominal loaded trajectory signature
        nominal_step = self.hdc.bind(
            self.hdc.bind(self.role_torque, self.torque_codebook[nominal_torque_bin]),
            self.hdc.bind(self.role_accel, self.accel_codebook[nominal_accel_bin]),
        )
        self.nominal_signature = self.hdc.bundle(
            [self.hdc.permute(nominal_step, shift=i) for i in range(self.window_size)]
        )

        # Rolling temporal state
        self.telemetry_history: List[np.ndarray] = []
        self.prev_velocity: Optional[float] = None
        self.prev_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Clear rolling telemetry history and derivative state."""
        self.telemetry_history.clear()
        self.prev_velocity = None
        self.prev_timestamp = None

    def quantize(self, value: float, min_val: float, max_val: float) -> int:
        """Discretize a continuous telemetry scalar into a codebook bin index."""
        clamped = max(min_val, min(value, max_val))
        normalized = (clamped - min_val) / (max_val - min_val)
        return int(normalized * (self.num_bins - 1))

    def step(
        self,
        effort: float,
        velocity: float,
        timestamp: float,
    ) -> DetectorResult:
        """Ingest one telemetry sample and run the Track B deterministic reflex audit."""
        t_start_ns = time.perf_counter_ns()

        # Numerical angular acceleration
        current_accel = 0.0
        if self.prev_velocity is not None and self.prev_timestamp is not None:
            dt = timestamp - self.prev_timestamp
            if dt > 0.0:
                current_accel = (velocity - self.prev_velocity) / dt

        self.prev_velocity = velocity
        self.prev_timestamp = timestamp

        # 1. Quantization & Role Binding
        t_bin = self.quantize(effort, self.t_min, self.t_max)
        a_bin = self.quantize(current_accel, self.a_min, self.a_max)

        v_torque_bound = self.hdc.bind(self.role_torque, self.torque_codebook[t_bin])
        v_accel_bound = self.hdc.bind(self.role_accel, self.accel_codebook[a_bin])
        step_vector = self.hdc.bind(v_torque_bound, v_accel_bound)

        # 2. Rolling Temporal Buffer Update
        self.telemetry_history.append(step_vector)
        if len(self.telemetry_history) > self.window_size:
            self.telemetry_history.pop(0)

        if len(self.telemetry_history) < self.window_size:
            t_elapsed_us = (time.perf_counter_ns() - t_start_ns) / 1000.0
            return DetectorResult(
                ready=False,
                payload_drop=False,
                hamming_distance=0.0,
                torque_bin=t_bin,
                accel_bin=a_bin,
                latency_us=t_elapsed_us,
            )

        # 3. Holographic Temporal Aggregation
        permuted_steps = [
            self.hdc.permute(vec, shift=i)
            for i, vec in enumerate(self.telemetry_history)
        ]
        active_signature = self.hdc.bundle(permuted_steps)

        # 4. Hamming Distance Anomaly Audit
        dist = self.hdc.hamming_distance(active_signature, self.nominal_signature)

        # 5. Socratic Absence Verification & First-Class AbsenceSignal Materialization
        payload_drop = dist > self.anomaly_threshold and t_bin <= self.absence_torque_bin_max
        absence_vec = (
            self.hdc.bind(self.role_absence, active_signature) if payload_drop else None
        )

        t_elapsed_us = (time.perf_counter_ns() - t_start_ns) / 1000.0

        return DetectorResult(
            ready=True,
            payload_drop=payload_drop,
            hamming_distance=dist,
            torque_bin=t_bin,
            accel_bin=a_bin,
            latency_us=t_elapsed_us,
            absence_vector=absence_vec,
        )
