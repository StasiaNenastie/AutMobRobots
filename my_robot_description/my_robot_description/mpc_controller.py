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

@dataclass
class SegmentInfo:
    ax: float
    ay: float
    bx: float
    by: float
    proj_x: float
    proj_y: float
    t: float
    dist_to_end: float

class MPCControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("mpc_controller")
        self.horizon = int(self.declare_parameter("horizon", 12).value)
        self.lookahead_points = int(self.declare_parameter("lookahead_points", 1).value)
        self.nv = int(self.declare_parameter("nv", 5).value)
        self.nw = int(self.declare_parameter("nw", 11).value)
        self.w_track = float(self.declare_parameter("w_track", 5.0).value)
        self.w_terminal = float(self.declare_parameter("w_terminal", 20.0).value)
        self.w_u = float(self.declare_parameter("w_u", 0.05).value)
        self.strict_sequential = bool(self.declare_parameter("strict_sequential", True).value)
        self.switch_dist = float(self.declare_parameter("switch_dist", 0.30).value)
        self.switch_t = float(self.declare_parameter("switch_t", 0.95).value)
        self.control_point_offset = float(self.declare_parameter("control_point_offset", 0.25).value)
        self.goal_tolerance = float(self.declare_parameter("goal_tolerance", 0.2).value)
        self.odom_topic = self.declare_parameter("odom_topic", "/odom").value
        self.cmd_vel_topic = self.declare_parameter("cmd_vel_topic", "/cmd_vel").value
        default_path = [
            0.0, 0.0,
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
        self.v_min = float(self.declare_parameter("v_min", 0.0).value)
        self.v_max = float(self.declare_parameter("v_max", 1.0).value)
        self.w_max = float(self.declare_parameter("w_max", 1.5).value)
        self.control_rate = float(self.declare_parameter("control_rate", 10.0).value)
        self.dt = 1.0 / max(self.control_rate, 1e-6)
        self.frame_id = self.declare_parameter("frame_id", "odom").value
        self.debug = bool(self.declare_parameter("debug", True).value)
        self.debug_markers_topic = self.declare_parameter("debug_markers_topic", "/mpc/debug_markers").value
        self.target_pose_topic = self.declare_parameter("target_pose_topic", "/mpc/target_pose").value
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.yaw: Optional[float] = None
        self.v_grid = self._linspace(self.v_min, self.v_max, self.nv)
        self.w_grid = self._linspace(-self.w_max, self.w_max, self.nw)
        self.seg_idx = 0
        self.sub = self.create_subscription(Odometry, self.odom_topic, self.on_odom, 10)
        self.pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)
        self.timer = self.create_timer(self.dt, self.on_timer)
        self.marker_pub = self.create_publisher(MarkerArray, self.debug_markers_topic, 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, self.target_pose_topic, 10)
        self.get_logger().info(
            f"odom={self.odom_topic} cmd_vel={self.cmd_vel_topic} points={len(self.path)} "
            f"N={self.horizon} dt={self.dt:.3f} nv={self.nv} nw={self.nw} strict={self.strict_sequential}"
        )

    @staticmethod
    def _linspace(a: float, b: float, n: int) -> List[float]:
        if n <= 1:
            return [a]
        step = (b - a) / (n - 1)
        return [a + i * step for i in range(n)]

    def publish_cmd(self, v: float, w: float) -> None:
        v = clamp(v, self.v_min, self.v_max)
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

    def _maybe_init_seg_idx(self) -> None:
        if self.x is None or self.y is None:
            return
        best_i = 0
        best_d2 = None
        for i, (wx, wy) in enumerate(self.path):
            dx = wx - self.x
            dy = wy - self.y
            d2 = dx * dx + dy * dy
            if best_d2 is None or d2 < best_d2:
                best_d2 = d2
                best_i = i
        self.seg_idx = int(clamp(best_i, 0, len(self.path) - 2))

    def _segment_info(self, seg_i: int, cx: float, cy: float) -> SegmentInfo:
        ax, ay = self.path[seg_i]
        bx, by = self.path[seg_i + 1]
        proj_x, proj_y, t = project_point_to_segment_with_t(cx, cy, ax, ay, bx, by)
        dist_to_end = math.hypot(cx - bx, cy - by)
        return SegmentInfo(ax=ax, ay=ay, bx=bx, by=by, proj_x=proj_x, proj_y=proj_y, t=t, dist_to_end=dist_to_end)

    def _advance_segment_if_needed(self, si: SegmentInfo) -> None:
        if self.seg_idx >= len(self.path) - 2:
            return
        if si.dist_to_end <= self.switch_dist or si.t >= self.switch_t:
            self.seg_idx += 1

    def _target_point(self) -> Tuple[float, float, int]:
        if self.strict_sequential:
            it = min(self.seg_idx + 1, len(self.path) - 1)
        else:
            it = min(self.seg_idx + max(1, self.lookahead_points), len(self.path) - 1)
        tx, ty = self.path[it]
        return tx, ty, it

    def rollout_cost(self, v: float, w: float, tx: float, ty: float) -> float:
        assert self.x is not None and self.y is not None and self.yaw is not None
        x = self.x
        y = self.y
        yaw = self.yaw
        J = 0.0
        for _ in range(self.horizon):
            x += v * math.cos(yaw) * self.dt
            y += v * math.sin(yaw) * self.dt
            yaw = wrap_to_pi(yaw + w * self.dt)
            dx = x - tx
            dy = y - ty
            J += self.w_track * (dx * dx + dy * dy)
        dxT = x - tx
        dyT = y - ty
        J += self.w_terminal * (dxT * dxT + dyT * dyT)
        J += self.w_u * (v * v + 0.5 * w * w)
        return J

    def publish_debug(self, si: SegmentInfo, tx: float, ty: float, it: int, best_v: float, best_w: float, best_J: float) -> None:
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
        a = Point(); a.x = float(si.ax); a.y = float(si.ay); a.z = 0.0
        b = Point(); b.x = float(si.bx); b.y = float(si.by); b.z = 0.0
        seg.points = [a, b]
        arr.markers.append(seg)
        pr = mk("projection", 2, Marker.SPHERE)
        pr.scale.x = 0.14
        pr.scale.y = 0.14
        pr.scale.z = 0.14
        pr.color.r = 0.9
        pr.color.g = 0.9
        pr.color.b = 0.9
        pr.color.a = 1.0
        pr.pose.position.x = float(si.proj_x)
        pr.pose.position.y = float(si.proj_y)
        arr.markers.append(pr)
        tg = mk("target", 3, Marker.SPHERE)
        tg.scale.x = 0.18
        tg.scale.y = 0.18
        tg.scale.z = 0.18
        tg.color.r = 0.8
        tg.color.g = 0.0
        tg.color.b = 1.0
        tg.color.a = 1.0
        tg.pose.position.x = float(tx)
        tg.pose.position.y = float(ty)
        arr.markers.append(tg)
        txt = mk("status", 4, Marker.TEXT_VIEW_FACING)
        txt.scale.z = 0.18
        txt.color.r = 1.0
        txt.color.g = 1.0
        txt.color.b = 1.0
        txt.color.a = 1.0
        txt.pose.position.x = float(tx)
        txt.pose.position.y = float(ty)
        txt.pose.position.z = 0.45
        txt.text = (
            f"seg={self.seg_idx}/{len(self.path)-2}  t={si.t:.2f}  dist_end={si.dist_to_end:.2f}  "
            f"it={it}  v={best_v:.2f}  w={best_w:.2f}  J={best_J:.1f}"
        )
        arr.markers.append(txt)
        self.marker_pub.publish(arr)
        ps = PoseStamped()
        ps.header.frame_id = self.frame_id
        ps.header.stamp = now
        ps.pose.position.x = float(tx)
        ps.pose.position.y = float(ty)
        if self.seg_idx < len(self.path) - 1:
            ax, ay = self.path[min(self.seg_idx, len(self.path) - 2)]
            bx, by = self.path[min(self.seg_idx + 1, len(self.path) - 1)]
            yaw = math.atan2(by - ay, bx - ax)
        else:
            yaw = 0.0
        qx, qy, qz, qw = quat_from_yaw(yaw)
        ps.pose.orientation.x = qx
        ps.pose.orientation.y = qy
        ps.pose.orientation.z = qz
        ps.pose.orientation.w = qw
        self.target_pose_pub.publish(ps)

    def on_timer(self) -> None:
        if self.x is None or self.y is None or self.yaw is None:
            return
        if not hasattr(self, "_seg_inited"):
            self._seg_inited = True
            self._maybe_init_seg_idx()
        gx, gy = self.path[-1]
        on_last_seg = self.seg_idx >= (len(self.path) - 2)
        if on_last_seg and math.hypot(gx - self.x, gy - self.y) <= self.goal_tolerance:
            self.get_logger().info("Goal reached. Stopping.")
            self.stop()
            return
        cx = self.x + self.control_point_offset * math.cos(self.yaw)
        cy = self.y + self.control_point_offset * math.sin(self.yaw)
        si = self._segment_info(self.seg_idx, cx, cy)
        self._advance_segment_if_needed(si)
        si = self._segment_info(self.seg_idx, cx, cy)
        tx, ty, it = self._target_point()
        best_J = None
        best_v = 0.0
        best_w = 0.0
        for v in self.v_grid:
            for w in self.w_grid:
                J = self.rollout_cost(v, w, tx, ty)
                if best_J is None or J < best_J:
                    best_J = J
                    best_v = v
                    best_w = w
        assert best_J is not None
        self.publish_cmd(best_v, best_w)
        self.publish_debug(si, tx, ty, it, best_v, best_w, best_J)

def main(args=None) -> None:
    rclpy.init(args=args)
    node = MPCControllerNode()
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
