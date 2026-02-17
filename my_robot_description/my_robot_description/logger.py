#!/usr/bin/env python3
import csv
import math
import os
import threading
from dataclasses import dataclass
from typing import Optional, List, Tuple

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
from std_srvs.srv import SetBool, Trigger

# matplotlib (headless-safe)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def stamp_to_float_sec(stamp) -> float:
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


def unwrap_angles(yaws: List[float]) -> List[float]:
    """Убирает скачки +/-pi для более красивого графика yaw(t)."""
    if not yaws:
        return []
    out = [yaws[0]]
    offset = 0.0
    prev = yaws[0]
    for a in yaws[1:]:
        da = a - prev
        if da > math.pi:
            offset -= 2.0 * math.pi
        elif da < -math.pi:
            offset += 2.0 * math.pi
        out.append(a + offset)
        prev = a
    return out


@dataclass
class Sample:
    t: float

    # odom
    odom_t: float
    x: float
    y: float
    yaw: float
    odom_vx: float
    odom_wz: float

    # cmd_vel
    cmd_t: float
    cmd_vx: float
    cmd_wz: float


class TrajectoryLogger(Node):
    """
    Логер:
    - слушает /odom и /cmd_vel
    - по триггеру начинает/останавливает запись
    - при stop: сохраняет CSV + строит matplotlib-графики
    """

    def __init__(self) -> None:
        super().__init__("traj_logger")

        # Parameters
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")

        self.declare_parameter("sample_hz", 20.0)
        self.declare_parameter("start_immediately", False)

        # Output
        self.declare_parameter("output_dir", "/home/fabian/ros2_ws/src/path_log")
        self.declare_parameter("file_prefix", "traj")
        self.declare_parameter("file_path", "")  # если задано — CSV пишем строго сюда

        # Plotting
        self.declare_parameter("plot_on_stop", True)
        self.declare_parameter("show_plots", False)  # требует GUI
        self.declare_parameter("waypoints", ["3,0", "6,4", "3,4", "3,1", "0,3"])

        self._lock = threading.Lock()
        self._recording = False
        self._t0: Optional[float] = None
        self._samples: List[Sample] = []

        self._last_odom: Optional[Odometry] = None
        self._last_cmd: Optional[Twist] = None
        self._last_cmd_time: Optional[float] = None

        self.odom_topic = str(self.get_parameter("odom_topic").value)
        self.cmd_topic = str(self.get_parameter("cmd_vel_topic").value)

        sample_hz = float(self.get_parameter("sample_hz").value)
        self.dt = 1.0 / max(1e-6, sample_hz)

        self.output_dir = str(self.get_parameter("output_dir").value)
        self.file_prefix = str(self.get_parameter("file_prefix").value)
        self.file_path = str(self.get_parameter("file_path").value)

        self.plot_on_stop = bool(self.get_parameter("plot_on_stop").value)
        self.show_plots = bool(self.get_parameter("show_plots").value)

        self.waypoints = self._parse_waypoints(list(self.get_parameter("waypoints").value))

        # Subs
        self.create_subscription(Odometry, self.odom_topic, self._on_odom, 50)
        self.create_subscription(Twist, self.cmd_topic, self._on_cmd, 50)

        # Trigger topic (relative)
        self.create_subscription(Bool, "~/record", self._on_record_topic, 10)

        # Services
        self.create_service(SetBool, "~/set_recording", self._srv_set_recording)
        self.create_service(Trigger, "~/dump", self._srv_dump)
        self.create_service(Trigger, "~/reset", self._srv_reset)

        # Timer
        self.create_timer(self.dt, self._on_timer)

        if bool(self.get_parameter("start_immediately").value):
            self._start_recording()

        self.get_logger().info(
            f"Listening odom={self.odom_topic}, cmd_vel={self.cmd_topic}, sample_hz={1.0/self.dt:.1f}"
        )
        self.get_logger().info(
            "Triggers: ~/set_recording (SetBool), ~/record (Bool), ~/dump (Trigger), ~/reset (Trigger)"
        )

    def _now_sec(self) -> float:
        return float(self.get_clock().now().nanoseconds) * 1e-9

    @staticmethod
    def _parse_waypoints(str_list: List[str]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        for s in str_list:
            parts = [p.strip() for p in s.split(",")]
            if len(parts) != 2:
                raise ValueError(f"Bad waypoint '{s}'. Use 'x,y'")
            out.append((float(parts[0]), float(parts[1])))
        return out

    # ---- callbacks ----

    def _on_odom(self, msg: Odometry) -> None:
        with self._lock:
            self._last_odom = msg

    def _on_cmd(self, msg: Twist) -> None:
        with self._lock:
            self._last_cmd = msg
            self._last_cmd_time = self._now_sec()

    def _on_record_topic(self, msg: Bool) -> None:
        if msg.data:
            self._start_recording()
        else:
            self._stop_recording_and_save()

    def _on_timer(self) -> None:
        with self._lock:
            if not self._recording or self._t0 is None:
                return
            odom = self._last_odom
            cmd = self._last_cmd
            cmd_t = self._last_cmd_time

        if odom is None or cmd is None or cmd_t is None:
            return

        p = odom.pose.pose.position
        q = odom.pose.pose.orientation
        yaw = yaw_from_quat(q.x, q.y, q.z, q.w)

        odom_vx = float(odom.twist.twist.linear.x)
        odom_wz = float(odom.twist.twist.angular.z)
        odom_t = stamp_to_float_sec(odom.header.stamp)

        now = self._now_sec()
        t = now - self._t0

        sample = Sample(
            t=t,
            odom_t=odom_t,
            x=float(p.x),
            y=float(p.y),
            yaw=float(yaw),
            odom_vx=odom_vx,
            odom_wz=odom_wz,
            cmd_t=cmd_t - self._t0,
            cmd_vx=float(cmd.linear.x),
            cmd_wz=float(cmd.angular.z),
        )

        with self._lock:
            self._samples.append(sample)

    # ---- recording control ----

    def _start_recording(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._recording = True
            self._t0 = self._now_sec()
            self._samples.clear()
        self.get_logger().info("Recording START")

    def _stop_recording_and_save(self) -> None:
        with self._lock:
            if not self._recording:
                return
            self._recording = False

        csv_path = self._write_csv()
        if not csv_path:
            self.get_logger().warn("Recording STOP. Nothing saved (no samples or error).")
            return

        self.get_logger().info(f"Recording STOP. Saved CSV: {csv_path}")

        if self.plot_on_stop:
            paths = self._write_plots(csv_path)
            if paths:
                self.get_logger().info("Saved plots:\n" + "\n".join(paths))

    def _make_output_path(self) -> str:
        if self.file_path:
            return self.file_path

        os.makedirs(self.output_dir, exist_ok=True)
        ts = int(self._now_sec())
        return os.path.join(self.output_dir, f"{self.file_prefix}_{ts}.csv")

    def _write_csv(self) -> str:
        with self._lock:
            samples = list(self._samples)

        if not samples:
            return ""

        path = self._make_output_path()

        try:
            with open(path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "t",
                    "odom_t", "x", "y", "yaw", "odom_vx", "odom_wz",
                    "cmd_t", "cmd_vx", "cmd_wz",
                ])
                for s in samples:
                    w.writerow([
                        f"{s.t:.6f}",
                        f"{s.odom_t:.9f}", f"{s.x:.6f}", f"{s.y:.6f}", f"{s.yaw:.6f}", f"{s.odom_vx:.6f}", f"{s.odom_wz:.6f}",
                        f"{s.cmd_t:.6f}", f"{s.cmd_vx:.6f}", f"{s.cmd_wz:.6f}",
                    ])
            return path
        except Exception as e:
            self.get_logger().error(f"CSV write failed: {e}")
            return ""

    def _write_plots(self, csv_path: str) -> List[str]:
        with self._lock:
            samples = list(self._samples)

        if not samples:
            return []

        base = os.path.splitext(csv_path)[0]
        out_paths: List[str] = []

        t = [s.t for s in samples]
        x = [s.x for s in samples]
        y = [s.y for s in samples]
        yaw = unwrap_angles([s.yaw for s in samples])

        # 1) XY trajectory
        fig = plt.figure()
        plt.plot(x, y, label="actual")
        if self.waypoints:
            wx = [p[0] for p in self.waypoints]
            wy = [p[1] for p in self.waypoints]
            plt.plot(wx, wy, marker="o", label="waypoints")
        plt.xlabel("x [m]")
        plt.ylabel("y [m]")
        plt.title("XY trajectory")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()
        p_xy = base + "_xy.png"
        fig.savefig(p_xy, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p_xy)

        # 2) x(t)
        fig = plt.figure()
        plt.plot(t, x)
        plt.xlabel("t [s]")
        plt.ylabel("x [m]")
        plt.title("x(t)")
        plt.grid(True)
        p_xt = base + "_x_t.png"
        fig.savefig(p_xt, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p_xt)

        # 3) y(t)
        fig = plt.figure()
        plt.plot(t, y)
        plt.xlabel("t [s]")
        plt.ylabel("y [m]")
        plt.title("y(t)")
        plt.grid(True)
        p_yt = base + "_y_t.png"
        fig.savefig(p_yt, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p_yt)

        # 4) yaw(t)
        fig = plt.figure()
        plt.plot(t, yaw)
        plt.xlabel("t [s]")
        plt.ylabel("yaw [rad] (unwrapped)")
        plt.title("yaw(t)")
        plt.grid(True)
        p_yaw = base + "_yaw_t.png"
        fig.savefig(p_yaw, dpi=160, bbox_inches="tight")
        plt.close(fig)
        out_paths.append(p_yaw)

        # Опционально показать (только если есть GUI)
        if self.show_plots:
            try:
                matplotlib.use("TkAgg")  # попытка переключиться на GUI backend
                import matplotlib.pyplot as plt2  # noqa: F401
                # При show_plots лучше запускать отдельный plotting-скрипт,
                # но оставим флаг как “best effort”.
            except Exception:
                self.get_logger().warn("show_plots=True, but GUI backend is not available. Only saved PNGs.")

        return out_paths

    # ---- services ----

    def _srv_set_recording(self, req: SetBool.Request, res: SetBool.Response) -> SetBool.Response:
        if req.data:
            self._start_recording()
            res.success = True
            res.message = "recording started"
        else:
            self._stop_recording_and_save()
            res.success = True
            res.message = "recording stopped (and saved)"
        return res

    def _srv_dump(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        csv_path = self._write_csv()
        if not csv_path:
            res.success = False
            res.message = "nothing saved (no samples or error)"
            return res

        msg = [f"saved csv: {csv_path}"]
        if self.plot_on_stop:
            paths = self._write_plots(csv_path)
            if paths:
                msg.append("plots:\n" + "\n".join(paths))
        res.success = True
        res.message = "\n".join(msg)
        return res

    def _srv_reset(self, _req: Trigger.Request, res: Trigger.Response) -> Trigger.Response:
        with self._lock:
            self._samples.clear()
        res.success = True
        res.message = "buffer cleared"
        return res


def main() -> None:
    rclpy.init()
    node = TrajectoryLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
