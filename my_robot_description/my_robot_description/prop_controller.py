#!/usr/bin/env python3
import math
import time
from typing import List, Tuple, Optional

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def normalize_angle(angle: float) -> float:
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    sin_yaw_cosp = 2.0 * (w * z + x * y)
    cos_yaw_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw_cosp, cos_yaw_cosp)


def parse_waypoints(waypoint_strings: List[str]) -> List[Tuple[float, float]]:
    waypoints = []
    
    for waypoint_str in waypoint_strings:
        parts = [part.strip() for part in waypoint_str.split(",")]
        
        if len(parts) != 2:
            raise ValueError(f"Invalid waypoint format '{waypoint_str}'. Expected 'x,y'")
        
        try:
            x = float(parts[0])
            y = float(parts[1])
            waypoints.append((x, y))
        except ValueError as e:
            raise ValueError(f"Failed to parse waypoint '{waypoint_str}': {e}")
    
    if not waypoints:
        raise ValueError("Waypoints list is empty. At least one waypoint required.")
    
    return waypoints


class PWaypointFollower(Node):
    def __init__(self) -> None:
        super().__init__("p_waypoint_follower")
        
        self._declare_parameters()
        self._load_parameters()
        
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.yaw: Optional[float] = None
        self.target_index: int = 0
        
        self.start_time: float = time.time()
        self.log_data: List[tuple] = []
        
        self._setup_ros_interfaces()
        
        self.timer = self.create_timer(0.05, self._control_loop_callback)
        
        self._log_startup_info()
    
    def _declare_parameters(self) -> None:
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        
        self.declare_parameter(
            "waypoints",
            ["0,0", "3,0", "6,4", "3,4", "3,1", "0,3"]
        )
        
        self.declare_parameter("k_rho", 0.4)
        self.declare_parameter("k_alpha", 2.0)
        
        self.declare_parameter("v_max", 0.35)
        self.declare_parameter("w_max", 1.2)
        
        self.declare_parameter("goal_tolerance", 0.2)
        
        self.declare_parameter("slow_down_angle", 0.7)
        self.declare_parameter("slow_down_gain", 0.2)
    
    def _load_parameters(self) -> None:
        self.odom_topic: str = self.get_parameter("odom_topic").value
        self.cmd_vel_topic: str = self.get_parameter("cmd_vel_topic").value
        
        waypoint_strings: List[str] = self.get_parameter("waypoints").value
        self.waypoints: List[Tuple[float, float]] = parse_waypoints(waypoint_strings)
        
        self.k_rho: float = float(self.get_parameter("k_rho").value)
        self.k_alpha: float = float(self.get_parameter("k_alpha").value)
        
        self.v_max: float = float(self.get_parameter("v_max").value)
        self.w_max: float = float(self.get_parameter("w_max").value)
        
        self.goal_tolerance: float = float(self.get_parameter("goal_tolerance").value)
        
        self.slow_down_angle: float = float(self.get_parameter("slow_down_angle").value)
        self.slow_down_gain: float = float(self.get_parameter("slow_down_gain").value)
    
    def _setup_ros_interfaces(self) -> None:
        self.cmd_publisher = self.create_publisher(
            Twist, 
            self.cmd_vel_topic, 
            10
        )
        
        self.odom_subscriber = self.create_subscription(
            Odometry,
            self.odom_topic,
            self._odometry_callback,
            10
        )
    
    def _log_startup_info(self) -> None:
        self.get_logger().info(f"Waypoints loaded: {self.waypoints}")
        self.get_logger().info(f"Subscribed to: {self.odom_topic}")
        self.get_logger().info(f"Publishing to: {self.cmd_vel_topic}")
    
    def _odometry_callback(self, msg: Odometry) -> None:
        position = msg.pose.pose.position
        orientation = msg.pose.pose.orientation
        
        self.x = float(position.x)
        self.y = float(position.y)
        self.yaw = quaternion_to_yaw(
            orientation.x, 
            orientation.y, 
            orientation.z, 
            orientation.w
        )
    
    def _publish_velocity_command(self, linear_velocity: float, angular_velocity: float) -> None:
        twist_msg = Twist()
        twist_msg.linear.x = float(linear_velocity)
        twist_msg.angular.z = float(angular_velocity)
        self.cmd_publisher.publish(twist_msg)
    
    def _stop_robot(self) -> None:
        self._publish_velocity_command(0.0, 0.0)
    
    def _shutdown_node(self) -> None:
        self._stop_robot()
        self.get_logger().info("Mission complete. Robot stopped.")
        
        if rclpy.ok():
            rclpy.shutdown()
    
    def _control_loop_callback(self) -> None:
        if self.x is None or self.y is None or self.yaw is None:
            return
        
        if self.target_index >= len(self.waypoints):
            self._shutdown_node()
            return
        
        target_x, target_y = self.waypoints[self.target_index]
        
        delta_x = target_x - self.x
        delta_y = target_y - self.y
        distance = math.hypot(delta_x, delta_y)
        
        if distance <= self.goal_tolerance:
            self.target_index += 1
            if self.target_index >= len(self.waypoints):
                self._shutdown_node()
            return
        
        desired_yaw = math.atan2(delta_y, delta_x)
        angle_error = normalize_angle(desired_yaw - self.yaw)
        
        angular_velocity = clamp(
            self.k_alpha * angle_error,
            -self.w_max,
            self.w_max
        )
        
        linear_velocity = clamp(
            self.k_rho * distance,
            0.0,
            self.v_max
        )
        
        if abs(angle_error) > self.slow_down_angle:
            linear_velocity *= self.slow_down_gain
        
        self._publish_velocity_command(linear_velocity, angular_velocity)
        
        elapsed_time = time.time() - self.start_time
        self.log_data.append((
            elapsed_time,
            self.x,
            self.y,
            self.yaw,
            target_x,
            target_y,
            linear_velocity,
            angular_velocity,
            self.target_index
        ))


def main() -> None:
    rclpy.init()
    
    node = PWaypointFollower()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Interrupted by user")
        node._stop_robot()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
