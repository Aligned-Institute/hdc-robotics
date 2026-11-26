#!/usr/bin/env python3
"""hdc_payload_drop_detector.py

ROS 2 Node: Deterministic Causal Telemetry Monitor using 10,000-bit HDC Algebra.
Subscribes to `/joint_states`, binds effort and acceleration into Track B hypervectors,
maintains a rolling temporal permutation buffer, and publishes `/safety/emergency_stop`
and `/safety/threat_classification` upon confirmed payload-drop absence anomalies.

Requires ROS 2 Humble or Jazzy (`rclpy`, `sensor_msgs`, `std_msgs`).
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, String

from hdc_robotics.detector import PayloadDropSupervisor


class HDCPayloadDropDetector(Node):
    """Real-time supervisory ROS 2 node executing deterministic threat detection."""

    def __init__(self) -> None:
        super().__init__("hdc_payload_drop_detector")

        self.declare_parameter("target_joint_index", 1)  # Shoulder pitch joint
        self.declare_parameter("window_size", 5)
        self.declare_parameter("anomaly_threshold", 0.42)
        self.declare_parameter("torque_min", -50.0)
        self.declare_parameter("torque_max", 50.0)
        self.declare_parameter("accel_min", -10.0)
        self.declare_parameter("accel_max", 10.0)

        self.target_joint = int(self.get_parameter("target_joint_index").value)

        self.supervisor = PayloadDropSupervisor(
            dim=10000,
            seed=2026,
            window_size=int(self.get_parameter("window_size").value),
            anomaly_threshold=float(self.get_parameter("anomaly_threshold").value),
            torque_min=float(self.get_parameter("torque_min").value),
            torque_max=float(self.get_parameter("torque_max").value),
            accel_min=float(self.get_parameter("accel_min").value),
            accel_max=float(self.get_parameter("accel_max").value),
        )

        self.subscription = self.create_subscription(
            JointState,
            "/joint_states",
            self.telemetry_callback,
            qos_profile=10,
        )
        self.safety_pub = self.create_publisher(Bool, "/safety/emergency_stop", 10)
        self.threat_pub = self.create_publisher(
            String, "/safety/threat_classification", 10
        )

        self.get_logger().info(
            "10,000-bit HDC Causal Supervisor active. Monitoring /joint_states for absence anomalies..."
        )

    def telemetry_callback(self, msg: JointState) -> None:
        if (
            len(msg.effort) <= self.target_joint
            or len(msg.velocity) <= self.target_joint
        ):
            return

        current_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        result = self.supervisor.step(
            effort=msg.effort[self.target_joint],
            velocity=msg.velocity[self.target_joint],
            timestamp=current_time,
        )

        if result.payload_drop:
            self.get_logger().error(
                f"[ABSENCE DETECTED] Payload Drop Confirmed! "
                f"Hamming Dist: {result.hamming_distance:.4f} | "
                f"Latency: {result.latency_us:.2f} us"
            )

            stop_cmd = Bool()
            stop_cmd.data = True
            self.safety_pub.publish(stop_cmd)

            threat_cmd = String()
            threat_cmd.data = (
                f"THREAT_PAYLOAD_DROP: Joint {self.target_joint} torque absence "
                f"(dist={result.hamming_distance:.3f}, latency={result.latency_us:.1f}us)"
            )
            self.threat_pub.publish(threat_cmd)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = HDCPayloadDropDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
