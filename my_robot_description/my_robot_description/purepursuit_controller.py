#!/usr/bin/env python3
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def wrap_to_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def parse_waypoints(str_list: List[str]) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for s in str_list:
        parts = [p.strip() for p in s.split(",")]
        if len(parts) != 2:
            raise ValueError(f"Bad waypoint '{s}'. Use 'x,y'")
        out.append((float(parts[0]), float(parts[1])))
    if not out:
        raise ValueError("Waypoints list is empty.")
    return out


@dataclass(frozen=True)
class Segment:
    x1: float
    y1: float
    x2: float
    y2: float
    length: float
    yaw: float


class PolylinePath:
    def __init__(self, waypoints: List[Tuple[float, float]]) -> None:
        pts = self._dedup_consecutive(waypoints)
        if len(pts) < 2:
            raise ValueError("Need at least 2 distinct waypoints for a path.")

        self.waypoints = pts
        self.segments: List[Segment] = []
        self.cum_len: List[float] = [0.0]

        total = 0.0
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            dx, dy = (x2 - x1), (y2 - y1)
            L = math.hypot(dx, dy)
            if L < 1e-9:
                continue
            yaw = math.atan2(dy, dx)
            self.segments.append(Segment(x1, y1, x2, y2, L, yaw))
            total += L
            self.cum_len.append(total)

        if not self.segments:
            raise ValueError("All segments are zero length (check waypoints).")

        self.total_length = self.cum_len[-1]

    @staticmethod
    def _dedup_consecutive(pts: List[Tuple[float, float]], eps: float = 1e-9) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for p in pts:
            if not out:
                out.append(p)
                continue
            if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
                out.append(p)
        return out

    def point_at_s(self, s: float) -> Tuple[float, float, int, float]:
        if s <= 0.0:
            seg0 = self.segments[0]
            return seg0.x1, seg0.y1, 0, seg0.yaw
        if s >= self.total_length:
            last_idx = len(self.segments) - 1
            seg = self.segments[last_idx]
            return seg.x2, seg.y2, last_idx, seg.yaw

        lo, hi = 0, len(self.segments) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.cum_len[mid] <= s <= self.cum_len[mid + 1]:
                seg_idx = mid
                break
            if s < self.cum_len[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        else:
            seg_idx = max(0, min(len(self.segments) - 1, lo))

        seg = self.segments[seg_idx]
        ds = s - self.cum_len[seg_idx]
        u = clamp(ds / seg.length, 0.0, 1.0)
        x = seg.x1 + u * (seg.x2 - seg.x1)
        y = seg.y1 + u * (seg.y2 - seg.y1)
        return x, y, seg_idx, seg.yaw

    def project_near(
        self,
        x: float,
        y: float,
        seg_hint: int,
        current_s: float,
        max_ahead_segments: int,
        backtrack_allow: float,
    ) -> Optional[Tuple[float, int, float, float, float, float]]:
        n = len(self.segments)
        start = clamp(seg_hint, 0, n - 1)
        end = min(n - 1, int(start) + max_ahead_segments)

        best = None
        min_dist = float("inf")

        min_s_allowed = max(0.0, current_s - backtrack_allow)

        for i in range(int(start), int(end) + 1):
            seg = self.segments[i]
            vx, vy = (seg.x2 - seg.x1), (seg.y2 - seg.y1)
            denom = vx * vx + vy * vy
            if denom < 1e-12:
                continue

            t = ((x - seg.x1) * vx + (y - seg.y1) * vy) / denom
            u = clamp(t, 0.0, 1.0)
            px = seg.x1 + u * vx
            py = seg.y1 + u * vy
            dist = math.hypot(x - px, y - py)

            s_proj = self.cum_len[i] + u * seg.length
            if s_proj < min_s_allowed:
                continue

            if dist < min_dist:
                min_dist = dist
                best = (s_proj, i, u, px, py, dist)

        return best


class PurePursuitFollower(Node):
    def __init__(self) -> None:
        super().__init__("pure_pursuit_follower")

        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")

        self.declare_parameter("debug_markers_topic", "/pp/debug_markers")
        self.declare_parameter("lookahead_pose_topic", "/pp/lookahead_pose")
        self.declare_parameter("frame_id", "odom")

        self.declare_parameter("waypoints", ["0,0", "3,0", "6,4", "3,4", "3,1", "0,3"])

        self.declare_parameter("lookahead_dist", 0.75)
        self.declare_parameter("v_max", 0.35)
        self.declare_parameter("w_max", 1.2)
        self.declare_parameter("k_v", 0.6)
        self.declare_parameter("v_min", 0.05)
        self.declare_parameter("goal_tolerance", 0.20)
        self.declare_parameter("goal_slow_dist", 0.60)

        self.declare_parameter("max_ahead_segments", 6)
        self.declare_parameter("backtrack_allow", 0.15)

        self.declare_parameter("x_forward_min", 0.05)
        self.declare_parameter("k_turn", 2.0)

        self.declare_parameter("curvature_slowdown", 0.8)

        self.odom_topic = self.get_parameter("odom_topic").get_parameter_value().string_value
        self.cmd_vel_topic = self.get_parameter("cmd_vel_topic").get_parameter_value().string_value
        self.debug_markers_topic = self.get_parameter("debug_markers_topic").get_parameter_value().string_value
        self.lookahead_pose_topic = self.get_parameter("lookahead_pose_topic").get_parameter_value().string_value
        self.frame_id = self.get_parameter("frame_id").get_parameter_value().string_value

        wp_str = self.get_parameter("waypoints").get_parameter_value().string_array_value
        waypoints = parse_waypoints(list(wp_str))
        self.path = PolylinePath(waypoints)

        self.lookahead_dist = float(self.get_parameter("lookahead_dist").value)
        self.v_max = float(self.get_parameter("v_max").value)
        self.w_max = float(self.get_parameter("w_max").value)
        self.k_v = float(self.get_parameter("k_v").value)
        self.v_min = float(self.get_parameter("v_min").value)
        self.goal_tolerance = float(self.get_parameter("goal_tolerance").value)
        self.goal_slow_dist = float(self.get_parameter("goal_slow_dist").value)
        self.max_ahead_segments = int(self.get_parameter("max_ahead_segments").value)
        self.backtrack_allow = float(self.get_parameter("backtrack_allow").value)
        self.x_forward_min = float(self.get_parameter("x_forward_min").value)
        self.k_turn = float(self.get_parameter("k_turn").value)
        self.curvature_slowdown = float(self.get_parameter("curvature_slowdown").value)

        if self.lookahead_dist <= 1e-3:
            raise ValueError("lookahead_dist must be > 0")

        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.yaw: Optional[float] = None

        self.s_progress = 0.0
        self.seg_hint = 0

        self.t0 = time.time()
        self.log_rows = []

        self.cmd_pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.odom_sub = self.create_subscription(Odometry, self.odom_topic, self.on_odom, 10)

        self.marker_pub = self.create_publisher(MarkerArray, self.debug_markers_topic, 10)
        self.lookahead_pose_pub = self.create_publisher(PoseStamped, self.lookahead_pose_topic, 10)

        self.timer = self.create_timer(0.05, self.on_timer)

        self.get_logger().info(f"Path length: {self.path.total_length:.3f} m, segments: {len(self.path.segments)}")
        self.get_logger().info(f"Sub: {self.odom_topic}  Pub: {self.cmd_vel_topic}")
        self.get_logger().info(f"Markers: {self.debug_markers_topic}  Lookahead pose: {self.lookahead_pose_topic}")

    def on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x = float(p.x)
        self.y = float(p.y)
        self.yaw = yaw_from_quat(q.x, q.y, q.z, q.w)

    def publish_cmd(self, v: float, w: float) -> None:
        t = Twist()
        t.linear.x = float(v)
        t.angular.z = float(w)
        self.cmd_pub.publish(t)

    def stop(self) -> None:
        self.publish_cmd(0.0, 0.0)

    def finish(self) -> None:
        self.stop()
        self.get_logger().info("Done. Stopped.")
        rclpy.shutdown()

    def on_timer(self) -> None:
        if self.x is None or self.y is None or self.yaw is None:
            return

        gx, gy = self.path.waypoints[-1]
        dist_to_goal = math.hypot(gx - self.x, gy - self.y)
        if dist_to_goal <= self.goal_tolerance and (self.path.total_length - self.s_progress) <= max(self.goal_tolerance, self.lookahead_dist * 0.5):
            self.publish_debug(self.s_progress, self.x, self.y, self.yaw, gx, gy, gx, gy, dist_to_goal, 0.0, 0.0, None, None)
            self.finish()
            return

        proj = self.path.project_near(
            self.x, self.y,
            seg_hint=self.seg_hint,
            current_s=self.s_progress,
            max_ahead_segments=self.max_ahead_segments,
            backtrack_allow=self.backtrack_allow,
        )
        if proj is not None:
            s_proj, seg_idx, u, px, py, _ = proj
            if s_proj > self.s_progress:
                self.s_progress = s_proj
            self.seg_hint = seg_idx
            proj_xy = (px, py)
        else:
            proj_xy = None

        lookahead_s = self.s_progress + self.lookahead_dist
        lx, ly, la_seg_idx, la_yaw = self.path.point_at_s(lookahead_s)

        ps = PoseStamped()
        ps.header.frame_id = self.frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x = float(lx)
        ps.pose.position.y = float(ly)
        qx, qy, qz, qw = quat_from_yaw(la_yaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        self.lookahead_pose_pub.publish(ps)

        dx = lx - self.x
        dy = ly - self.y

        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)
        x_r = cy * dx + sy * dy
        y_r = -sy * dx + cy * dy

        alpha = wrap_to_pi(math.atan2(dy, dx) - self.yaw)

        if x_r <= self.x_forward_min:
            v_cmd = 0.0
            w_cmd = clamp(self.k_turn * alpha, -self.w_max, self.w_max)
            curvature = None
        else:
            curvature = 2.0 * y_r / (self.lookahead_dist * self.lookahead_dist)

            v_cmd = min(self.v_max, self.k_v * dist_to_goal)
            v_cmd = max(0.0, v_cmd)

            if dist_to_goal > self.goal_slow_dist:
                v_cmd = max(v_cmd, self.v_min)

            if dist_to_goal < self.goal_slow_dist and self.goal_slow_dist > 1e-6:
                v_cmd *= clamp(dist_to_goal / self.goal_slow_dist, 0.0, 1.0)

            v_cmd *= 1.0 / (1.0 + self.curvature_slowdown * abs(curvature))

            w_cmd = clamp(v_cmd * curvature, -self.w_max, self.w_max)

        self.publish_cmd(v_cmd, w_cmd)

        self.publish_debug(
            self.s_progress,
            self.x, self.y, self.yaw,
            gx, gy,
            lx, ly,
            dist_to_goal,
            v_cmd, w_cmd,
            proj_xy,
            curvature,
        )

        t = time.time() - self.t0
        self.log_rows.append((t, self.x, self.y, self.yaw, self.s_progress, lx, ly, v_cmd, w_cmd))

    def publish_debug(
        self,
        s_progress: float,
        x: float, y: float, yaw: float,
        gx: float, gy: float,
        lx: float, ly: float,
        dist_to_goal: float,
        v_cmd: float, w_cmd: float,
        proj_xy: Optional[Tuple[float, float]],
        curvature: Optional[float],
    ) -> None:
        now = self.get_clock().now().to_msg()

        arr = MarkerArray()

        def mk(ns: str, mid: int, mtype: int) -> Marker:
            m = Marker()
            m.header.frame_id = self.frame_id
            m.header.stamp = now
            m.ns = ns
            m.id = mid
            m.type = mtype
            m.action = Marker.ADD
            return m

        m_path = mk("path", 0, Marker.LINE_STRIP)
        m_path.scale.x = 0.05
        m_path.color.r = 0.1
        m_path.color.g = 0.9
        m_path.color.b = 0.2
        m_path.color.a = 1.0
        for (px, py) in self.path.waypoints:
            p = Point()
            p.x = float(px)
            p.y = float(py)
            p.z = 0.0
            m_path.points.append(p)
        arr.markers.append(m_path)

        m_circle = mk("lookahead", 10, Marker.LINE_STRIP)
        m_circle.scale.x = 0.03
        m_circle.color.r = 0.2
        m_circle.color.g = 0.6
        m_circle.color.b = 1.0
        m_circle.color.a = 0.8
        steps = 48
        for i in range(steps + 1):
            a = 2.0 * math.pi * i / steps
            p = Point()
            p.x = float(x + self.lookahead_dist * math.cos(a))
            p.y = float(y + self.lookahead_dist * math.sin(a))
            p.z = 0.0
            m_circle.points.append(p)
        arr.markers.append(m_circle)

        m_robot = mk("robot", 1, Marker.ARROW)
        m_robot.scale.x = 0.45
        m_robot.scale.y = 0.10
        m_robot.scale.z = 0.10
        m_robot.color.r = 1.0
        m_robot.color.g = 0.7
        m_robot.color.b = 0.1
        m_robot.color.a = 1.0
        m_robot.pose.position.x = float(x)
        m_robot.pose.position.y = float(y)
        qx, qy, qz, qw = quat_from_yaw(yaw)
        m_robot.pose.orientation.x = qx
        m_robot.pose.orientation.y = qy
        m_robot.pose.orientation.z = qz
        m_robot.pose.orientation.w = qw
        arr.markers.append(m_robot)

        m_lh = mk("lookahead", 2, Marker.SPHERE)
        m_lh.scale.x = 0.22
        m_lh.scale.y = 0.22
        m_lh.scale.z = 0.22
        m_lh.color.r = 1.0
        m_lh.color.g = 0.2
        m_lh.color.b = 0.2
        m_lh.color.a = 1.0
        m_lh.pose.position.x = float(lx)
        m_lh.pose.position.y = float(ly)
        arr.markers.append(m_lh)

        if proj_xy is not None:
            px, py = proj_xy
            m_proj = mk("projection", 3, Marker.SPHERE)
            m_proj.scale.x = 0.14
            m_proj.scale.y = 0.14
            m_proj.scale.z = 0.14
            m_proj.color.r = 0.9
            m_proj.color.g = 0.9
            m_proj.color.b = 0.9
            m_proj.color.a = 1.0
            m_proj.pose.position.x = float(px)
            m_proj.pose.position.y = float(py)
            arr.markers.append(m_proj)

        m_goal = mk("goal", 4, Marker.SPHERE)
        m_goal.scale.x = 0.18
        m_goal.scale.y = 0.18
        m_goal.scale.z = 0.18
        m_goal.color.r = 0.8
        m_goal.color.g = 0.0
        m_goal.color.b = 1.0
        m_goal.color.a = 1.0
        m_goal.pose.position.x = float(gx)
        m_goal.pose.position.y = float(gy)
        arr.markers.append(m_goal)

        m_txt = mk("status", 5, Marker.TEXT_VIEW_FACING)
        m_txt.scale.z = 0.18
        m_txt.color.r = 1.0
        m_txt.color.g = 1.0
        m_txt.color.b = 1.0
        m_txt.color.a = 1.0
        m_txt.pose.position.x = float(x)
        m_txt.pose.position.y = float(y)
        m_txt.pose.position.z = 0.45
        if curvature is None:
            curv_s = "N/A"
        else:
            curv_s = f"{curvature:+.3f}"
        m_txt.text = f"s={s_progress:.2f}  dist_goal={dist_to_goal:.2f}  v={v_cmd:.2f}  w={w_cmd:.2f}  kappa={curv_s}"
        arr.markers.append(m_txt)

        self.marker_pub.publish(arr)


def main() -> None:
    rclpy.init()
    node = PurePursuitFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
