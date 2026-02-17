from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple, List

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray


def parse_waypoints_flat(arr: List[float]) -> List[Tuple[float, float]]:
    if len(arr) < 4 or (len(arr) % 2) != 0:
        raise ValueError("waypoints_flat must be [x1,y1,x2,y2,...] with even length >= 4")

    pts: List[Tuple[float, float]] = []
    for i in range(0, len(arr), 2):
        pts.append((float(arr[i]), float(arr[i + 1])))
    return pts


def wrap_to_pi(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def clamp(v: float, v_min: float, v_max: float) -> float:
    return max(v_min, min(v_max, v))


def yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def quat_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw * 0.5), math.cos(yaw * 0.5))


def make_twist(v: float, w: float) -> Twist:
    t = Twist()
    t.linear.x = float(v)
    t.angular.z = float(w)
    return t


@dataclass
class SegmentMatch:
    seg_idx: int
    ax: float
    ay: float
    bx: float
    by: float
    proj_x: float
    proj_y: float
    t: float
    dist: float
    cte_signed: float
    path_yaw: float


def project_point_to_segment_with_t(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> Tuple[float, float, float]:
    vx = bx - ax
    vy = by - ay
    wx = px - ax
    wy = py - ay

    vv = vx * vx + vy * vy
    if vv < 1e-12:
        return ax, ay, 0.0

    t = (wx * vx + wy * vy) / vv
    t = clamp(t, 0.0, 1.0)
    return ax + t * vx, ay + t * vy, t


class StanleyControllerNode(Node):

    def __init__(self) -> None:
        super().__init__("stanley_controller")

        self.k_cte = float(self.declare_parameter("k_cte", 1.0).value)
        self.softening = float(self.declare_parameter("softening", 0.3).value)

        self.wheelbase = float(self.declare_parameter("wheelbase", 0.5).value)
        self.delta_max = float(self.declare_parameter("delta_max", 0.8).value)

        self.v_cmd = float(self.declare_parameter("v_cmd", 0.25).value)
        self.v_max = float(self.declare_parameter("v_max", 1.0).value)
        self.w_max = float(self.declare_parameter("w_max", 1.5).value)

        self.switch_dist = float(self.declare_parameter("switch_dist", 0.30).value)
        self.switch_t = float(self.declare_parameter("switch_t", 0.95).value)
        self.ahead_segments = int(self.declare_parameter("ahead_segments", 1).value)
        self.segment_penalty = float(self.declare_parameter("segment_penalty", 2.0).value)

        self.control_point_offset = float(self.declare_parameter("control_point_offset", 0.25).value)
        self.invert_cte_sign = bool(self.declare_parameter("invert_cte_sign", False).value)

        self.slow_down_angle = float(self.declare_parameter("slow_down_angle", 0.7).value)
        self.slow_down_gain = float(self.declare_parameter("slow_down_gain", 0.35).value)
        self.v_for_turn_min = float(self.declare_parameter("v_for_turn_min", 0.10).value)

        self.rotate_in_place_angle = float(self.declare_parameter("rotate_in_place_angle", 1.2).value)
        self.rotate_w_gain = float(self.declare_parameter("rotate_w_gain", 2.0).value)

        self.goal_tolerance = float(self.declare_parameter("goal_tolerance", 0.2).value)
        self.odom_topic = self.declare_parameter("odom_topic", "/odom").value
        self.cmd_vel_topic = self.declare_parameter("cmd_vel_topic", "/cmd_vel").value

        self.frame_id = self.declare_parameter("frame_id", "odom").value
        self.debug = bool(self.declare_parameter("debug", True).value)
        self.debug_markers_topic = self.declare_parameter("debug_markers_topic", "/stanley/debug_markers").value
        self.target_pose_topic = self.declare_parameter("target_pose_topic", "/stanley/target_pose").value

        default_path = [
            3.0, 0.0,
            6.0, 4.0,
            3.0, 4.0,
            3.0, 1.0,
            0.0, 3.0,
        ]
        self.waypoints_flat = list(self.declare_parameter("waypoints_flat", default_path).value)
        self.path = parse_waypoints_flat(self.waypoints_flat)
        if len(self.path) < 2:
            raise ValueError("Need at least 2 waypoints")

        self.control_rate = float(self.declare_parameter("control_rate", 20.0).value)
        self.dt = 1.0 / max(self.control_rate, 1e-6)

        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.yaw: Optional[float] = None

        self.seg_idx: int = 0

        self.sub = self.create_subscription(Odometry, self.odom_topic, self.on_odom, 10)
        self.pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.timer = self.create_timer(self.dt, self.on_timer)

        self.marker_pub = self.create_publisher(MarkerArray, self.debug_markers_topic, 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, self.target_pose_topic, 10)

        self.get_logger().info(f"odom={self.odom_topic} cmd_vel={self.cmd_vel_topic} points={len(self.path)}")

    def publish_cmd(self, v: float, w: float) -> None:
        v = clamp(v, 0.0, self.v_max)
        w = clamp(w, -self.w_max, self.w_max)
        self.pub.publish(make_twist(v, w))

    def stop(self) -> None:
        self.publish_cmd(0.0, 0.0)

    def on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x = float(p.x)
        self.y = float(p.y)
        self.yaw = yaw_from_quat(q.x, q.y, q.z, q.w)

    def _match_on_segment(self, seg_i: int, cx: float, cy: float) -> SegmentMatch:
        ax, ay = self.path[seg_i]
        bx, by = self.path[seg_i + 1]

        proj_x, proj_y, t = project_point_to_segment_with_t(cx, cy, ax, ay, bx, by)
        dist = math.hypot(cx - proj_x, cy - proj_y)

        seg_dx = bx - ax
        seg_dy = by - ay
        path_yaw = math.atan2(seg_dy, seg_dx)

        cross = seg_dx * (cy - proj_y) - seg_dy * (cx - proj_x)
        sign = 1.0 if cross >= 0.0 else -1.0

        cte_signed = -sign * dist
        if self.invert_cte_sign:
            cte_signed = -cte_signed

        return SegmentMatch(
            seg_idx=seg_i,
            ax=ax, ay=ay, bx=bx, by=by,
            proj_x=proj_x, proj_y=proj_y, t=t,
            dist=dist, cte_signed=cte_signed, path_yaw=path_yaw,
        )

    def _choose_active_segment(self, cx: float, cy: float) -> SegmentMatch:
        n_seg = len(self.path) - 1
        curr = self.seg_idx
        last_allowed = min(n_seg - 1, curr + max(0, self.ahead_segments))

        m_curr = self._match_on_segment(curr, cx, cy)

        best = m_curr
        best_cost = m_curr.dist

        dist_to_curr_end = math.hypot(cx - m_curr.bx, cy - m_curr.by)
        can_advance_now = (dist_to_curr_end <= self.switch_dist) or (m_curr.t >= self.switch_t)

        for i in range(curr + 1, last_allowed + 1):
            if not can_advance_now:
                break
            mi = self._match_on_segment(i, cx, cy)
            cost = mi.dist + (i - curr) * self.segment_penalty
            if cost < best_cost:
                best = mi
                best_cost = cost

        if best.seg_idx > self.seg_idx:
            self.seg_idx = best.seg_idx

        return best

    def _maybe_advance_segment(self, m: SegmentMatch, cx: float, cy: float) -> None:
        n_seg = len(self.path) - 1
        if self.seg_idx >= n_seg - 1:
            return

        dist_to_end = math.hypot(cx - m.bx, cy - m.by)
        if dist_to_end <= self.switch_dist or m.t >= self.switch_t:
            self.seg_idx = min(self.seg_idx + 1, n_seg - 1)

    def publish_debug(self, m: SegmentMatch, cx: float, cy: float, v: float, w: float, delta: float) -> None:
        if not self.debug:
            return

        now = self.get_clock().now().to_msg()
        arr = MarkerArray()

        def mk(ns: str, mid: int, mtype: int) -> Marker:
            mm = Marker()
            mm.header.frame_id = self.frame_id
            mm.header.stamp = now
            mm.ns = ns
            mm.id = mid
            mm.type = mtype
            mm.action = Marker.ADD
            return mm

        pth = mk("path", 0, Marker.LINE_STRIP)
        pth.scale.x = 0.05
        pth.color.r = 0.1
        pth.color.g = 0.9
        pth.color.b = 0.2
        pth.color.a = 1.0
        for (wx, wy) in self.path:
            pp = Point()
            pp.x = float(wx)
            pp.y = float(wy)
            pp.z = 0.0
            pth.points.append(pp)
        arr.markers.append(pth)

        seg = mk("active_seg", 1, Marker.LINE_LIST)
        seg.scale.x = 0.08
        seg.color.r = 1.0
        seg.color.g = 0.7
        seg.color.b = 0.1
        seg.color.a = 1.0
        a = Point(); a.x = float(m.ax); a.y = float(m.ay); a.z = 0.0
        b = Point(); b.x = float(m.bx); b.y = float(m.by); b.z = 0.0
        seg.points = [a, b]
        arr.markers.append(seg)

        cp = mk("control", 2, Marker.SPHERE)
        cp.scale.x = 0.14
        cp.scale.y = 0.14
        cp.scale.z = 0.14
        cp.color.r = 1.0
        cp.color.g = 1.0
        cp.color.b = 0.2
        cp.color.a = 1.0
        cp.pose.position.x = float(cx)
        cp.pose.position.y = float(cy)
        arr.markers.append(cp)

        pr = mk("projection", 3, Marker.SPHERE)
        pr.scale.x = 0.16
        pr.scale.y = 0.16
        pr.scale.z = 0.16
        pr.color.r = 0.9
        pr.color.g = 0.9
        pr.color.b = 0.9
        pr.color.a = 1.0
        pr.pose.position.x = float(m.proj_x)
        pr.pose.position.y = float(m.proj_y)
        arr.markers.append(pr)

        cte = mk("cte", 4, Marker.LINE_LIST)
        cte.scale.x = 0.04
        cte.color.r = 0.2
        cte.color.g = 0.6
        cte.color.b = 1.0
        cte.color.a = 0.9
        p1 = Point(); p1.x = float(m.proj_x); p1.y = float(m.proj_y); p1.z = 0.0
        p2 = Point(); p2.x = float(cx); p2.y = float(cy); p2.z = 0.0
        cte.points = [p1, p2]
        arr.markers.append(cte)

        txt = mk("status", 5, Marker.TEXT_VIEW_FACING)
        txt.scale.z = 0.18
        txt.color.r = 1.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 1.0
        txt.pose.position.x = float(cx)
        txt.pose.position.y = float(cy)
        txt.pose.position.z = 0.45
        txt.text = (
            f"seg={self.seg_idx}/{len(self.path)-2}  t={m.t:.2f}  dist={m.dist:.2f}  "
            f"cte={m.cte_signed:+.2f}  delta={delta:+.2f}  v={v:.2f}  w={w:.2f}"
        )
        arr.markers.append(txt)

        self.marker_pub.publish(arr)

        ps = PoseStamped()
        ps.header.frame_id = self.frame_id
        ps.header.stamp = now
        ps.pose.position.x = float(m.proj_x)
        ps.pose.position.y = float(m.proj_y)
        qx, qy, qz, qw = quat_from_yaw(m.path_yaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        self.target_pose_pub.publish(ps)

    def on_timer(self) -> None:
        if self.x is None or self.y is None or self.yaw is None:
            return

        gx, gy = self.path[-1]
        if self.seg_idx >= (len(self.path) - 2) and math.hypot(gx - self.x, gy - self.y) <= self.goal_tolerance:
            self.get_logger().info("Goal reached. Stopping.")
            self.stop()
            return

        cx = self.x + self.control_point_offset * math.cos(self.yaw)
        cy = self.y + self.control_point_offset * math.sin(self.yaw)

        m = self._choose_active_segment(cx, cy)

        self._maybe_advance_segment(m, cx, cy)
        m = self._match_on_segment(self.seg_idx, cx, cy)

        heading_err = wrap_to_pi(m.path_yaw - self.yaw)

        v = clamp(self.v_cmd, 0.0, self.v_max)

        delta = heading_err + math.atan2(self.k_cte * m.cte_signed, v + self.softening)
        delta = wrap_to_pi(delta)
        delta = clamp(delta, -self.delta_max, self.delta_max)

        if abs(heading_err) > self.rotate_in_place_angle and m.dist > self.switch_dist:
            v_cmd = 0.0
            w_cmd = clamp(self.rotate_w_gain * heading_err, -self.w_max, self.w_max)
            self.publish_cmd(v_cmd, w_cmd)
            self.publish_debug(m, cx, cy, v_cmd, w_cmd, delta)
            return

        if abs(delta) > self.slow_down_angle:
            v *= self.slow_down_gain

        L = max(self.wheelbase, 1e-3)
        v_for_turn = max(v, self.v_for_turn_min) if v > 0.0 else 0.0
        w = (v_for_turn / L) * math.tan(delta)

        self.publish_cmd(v, w)
        self.publish_debug(m, cx, cy, v, w, delta)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StanleyControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
