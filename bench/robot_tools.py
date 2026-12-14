"""The robot tools every model gets. Same names, same schemas, same behavior.

Coordinates: models point in the camera image using 0-1000 normalized coords
(x = left->right, y = top->bottom). A homography from calibration maps that to
the robot's table (x, y) in meters. Height is given in cm above the table.

Wrist camera: the camera rides on the gripper, so get_image first moves the arm
to a fixed "look pose" (saved by calibration). Every photo then has the same
viewpoint, and one homography is valid for all of them.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT

CALIB_PATH = ROOT / "calibration" / "camera_to_robot.json"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
IK_SEED = np.array([0.0, -30.0, 30.0, 90.0, 0.0])  # mid-range pose, gripper pointing down
ARM_SHAPES = [(-30.0, 30.0, 90.0), (0.0, 0.0, 90.0), (-60.0, 60.0, 60.0), (20.0, -20.0, 90.0)]  # lift, elbow, wrist


GRIPPER_DEG_PER_UNIT = 1.296  # 0-100 gripper scale spans ~130 deg of jaw rotation (motor calibration range)


def jaw_center_offset(kin, open_value: float) -> np.ndarray:
    """Where the middle of the open jaws is, relative to the fixed jaw tip, in the gripper frame (m).

    The tip frame (and calibration) is the fixed jaw tip. The moving jaw swings out to one
    side, so to put an object between the jaws, aim this far from the object's center.
    """
    rb = kin.robot
    rb.set_joint("gripper", 0.0)
    rb.update_kinematics()
    Tj0, Tf = rb.get_T_world_frame("moving_jaw_so101_v1_link"), rb.get_T_world_frame("gripper_frame_link")
    tip_in_jaw = np.linalg.inv(Tj0) @ np.r_[Tf[:3, 3], 1]  # closed: the jaw tips meet at the tip frame
    rb.set_joint("gripper", np.radians(open_value * GRIPPER_DEG_PER_UNIT))
    rb.update_kinematics()
    tip_open = (rb.get_T_world_frame("moving_jaw_so101_v1_link") @ tip_in_jaw)[:3]
    rb.set_joint("gripper", 0.0)
    rb.update_kinematics()
    d_local = Tf[:3, :3].T @ (tip_open - Tf[:3, 3])
    return np.array([d_local[0] / 2, d_local[1] / 2, 0.0])  # sideways only


def solve_ik(kin, T: np.ndarray, current: np.ndarray, tol: float = 0.002) -> tuple[np.ndarray, float]:
    """Joint angles (deg) that put the gripper tip at T. Returns (q, position error in m).

    The placo solver takes one step per call and can get stuck in a bad local
    minimum, so try several starting poses: the current one, then poses with the
    base turned toward the target, and keep the best.
    """
    pan = np.degrees(np.arctan2(T[1, 3], T[0, 3]))
    seeds = [current, IK_SEED] + [np.array([s * pan, *shape, 0.0]) for s in (1, -1) for shape in ARM_SHAPES]
    best_q, best_err = current, np.inf
    for seed in seeds:
        q = seed.astype(float).copy()
        for _ in range(100):
            # low orientation weight: exact position, gripper roughly pointing down
            q = kin.inverse_kinematics(q, T, position_weight=1.0, orientation_weight=0.002)
        err = float(np.linalg.norm(kin.forward_kinematics(q)[:3, 3] - T[:3, 3]))
        if err < best_err:
            best_q, best_err = q, err
        if err <= tol:
            break
    return best_q, best_err

# ---------------------------------------------------------------- tool schemas
# Plain JSON Schema. Each agent adapter wraps these in its provider's format.
TOOLS = [
    {
        "name": "get_image",
        "description": (
            "Take a photo of the table from above and return it. The arm first moves to its fixed "
            "camera pose, so every photo has the same viewpoint and coordinates stay valid."
        ),
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "move_to",
        "description": (
            "Move the gripper tip above a point in the camera image. x and y are normalized image "
            "coordinates from 0 to 1000 (x: left->right, y: top->bottom). z_cm is the height of the "
            "gripper tip above the table in centimeters (0.5 = touching the table, 10 = safe travel height)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "0-1000, left to right in the image"},
                "y": {"type": "number", "description": "0-1000, top to bottom in the image"},
                "z_cm": {"type": "number", "description": "height above table in cm"},
            },
            "required": ["x", "y", "z_cm"],
            "additionalProperties": False,
        },
    },
    {
        "name": "open_gripper",
        "description": "Open the gripper.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "close_gripper",
        "description": "Close the gripper to grasp an object.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "home",
        "description": "Move the arm to its safe home pose.",
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
    },
    {
        "name": "task_complete",
        "description": "Call this once when you believe the task is finished.",
        "parameters": {
            "type": "object",
            "properties": {"success": {"type": "boolean"}, "note": {"type": "string"}},
            "required": ["success", "note"],
            "additionalProperties": False,
        },
    },
]


@dataclass
class ToolResult:
    text: str
    image_jpeg: bytes | None = None
    done: bool = False


class OpenCVCam:
    """Any webcam, including side-by-side stereo cameras."""

    def __init__(self, cc: dict):
        self.cc = cc
        self.cap = cv2.VideoCapture(cc["index"])
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cc["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cc["height"])
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError(f"camera index {cc['index']} gives no image; check camera.index (scripts/probe_cameras.py)")
        if frame.shape[1] != cc["width"] or frame.shape[0] != cc["height"]:
            raise RuntimeError(
                f"camera index {cc['index']} gives {frame.shape[1]}x{frame.shape[0]}, expected "
                f"{cc['width']}x{cc['height']}: probably the wrong camera (indexes shift when cameras are "
                "plugged in). Find the right one with scripts/probe_cameras.py and set camera.index.")

    def read(self, flush: int = 3) -> np.ndarray:
        for _ in range(flush):  # drop stale buffered frames
            self.cap.read()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        return crop_eye(frame, self.cc)

    def release(self) -> None:
        self.cap.release()


class RealSenseCam:
    """Intel RealSense color stream via pyrealsense2 directly. Depth is not used.

    LeRobot's RealSense driver crashes on macOS, so this uses the plain pipeline.
    On macOS it needs sudo, and nothing else may be using the camera.
    """

    def __init__(self, cc: dict):
        import pyrealsense2 as rs

        self.rs, self.cc = rs, cc
        try:
            self._start()
        except RuntimeError as e:  # often a stuck camera after an earlier run
            print(f"RealSense: {e}; resetting the camera and retrying...", flush=True)
            self._hardware_reset()
            self._start()

    def _start(self) -> None:
        rs, cc = self.rs, self.cc
        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_device(str(cc["serial_number_or_name"]))
        cfg.enable_stream(rs.stream.color, cc["width"], cc["height"], rs.format.bgr8, cc["fps"])
        self.pipe.start(cfg)
        try:
            self.pipe.wait_for_frames(10000)  # first frame can be slow
            for _ in range(30):  # let auto-exposure settle
                self.pipe.wait_for_frames(5000)
        except RuntimeError:
            self.pipe.stop()
            raise

    def _hardware_reset(self) -> None:
        serial = str(self.cc["serial_number_or_name"])
        for d in self.rs.context().query_devices():
            if d.get_info(self.rs.camera_info.serial_number) == serial:
                d.hardware_reset()
        time.sleep(3)
        for _ in range(20):  # wait for it to come back on USB
            if any(d.get_info(self.rs.camera_info.serial_number) == serial
                   for d in self.rs.context().query_devices()):
                time.sleep(2)
                return
            time.sleep(1)
        raise RuntimeError("RealSense did not come back after reset; unplug and replug it")

    def read(self, flush: int = 2) -> np.ndarray:
        for _ in range(flush):  # make sure the frame is fresh
            self.pipe.wait_for_frames(5000)
        frame = self.pipe.wait_for_frames(5000).get_color_frame()
        if not frame:
            raise RuntimeError("RealSense returned no color frame")
        return np.asanyarray(frame.get_data()).copy()

    def release(self) -> None:
        self.pipe.stop()


def open_camera(cc: dict):
    kind = cc.get("type", "opencv")
    if kind == "realsense":
        return RealSenseCam(cc)
    if kind == "opencv":
        return OpenCVCam(cc)
    raise ValueError(f"unknown camera type {kind!r} (use opencv or realsense)")


def crop_eye(frame: np.ndarray, cc: dict) -> np.ndarray:
    """Side-by-side stereo cameras send both eyes in one frame; keep one."""
    eye = str(cc.get("stereo", "none")).lower()
    if eye in ("none", "false", ""):
        return frame
    half = frame.shape[1] // 2
    return frame[:, :half] if eye == "left" else frame[:, half:]


def read_frame(cam, cc: dict, flush: int = 3) -> np.ndarray:
    """One BGR frame, exactly as the models will see it."""
    return cam.read(flush)


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------- base class
@dataclass
class RobotBase:
    cfg: dict
    log: list = field(default_factory=list)
    trial_dir: Path | None = None  # if set, every photo the model sees is saved here

    def call(self, name: str, args: dict) -> ToolResult:
        """Dispatch a model's tool call. Errors go back to the model as text."""
        t0 = time.time()
        try:
            if name == "get_image":
                r = ToolResult("Here is the current camera image.", self.get_image())
            elif name == "move_to":
                x, y, z = float(args["x"]), float(args["y"]), float(args["z_cm"])
                if not (0 <= x <= 1000 and 0 <= y <= 1000):
                    raise ValueError("x and y must be between 0 and 1000")
                self.move_to(x, y, z)
                r = ToolResult(f"Moved to x={x:.0f}, y={y:.0f}, z={z:.1f} cm.")
            elif name == "open_gripper":
                self.set_gripper(self.cfg["motion"]["gripper_open"])
                r = ToolResult("Gripper open.")
            elif name == "close_gripper":
                self.set_gripper(self.cfg["motion"]["gripper_closed"])
                r = ToolResult("Gripper closed.")
            elif name == "home":
                self.home()
                r = ToolResult("Arm at home.")
            elif name == "task_complete":
                r = ToolResult("Recorded.", done=True)
            else:
                r = ToolResult(f"Error: unknown tool {name}")
        except Exception as e:  # report to the model, keep the trial going
            r = ToolResult(f"Error: {e}")
        entry = {"tool": name, "args": args, "result": r.text, "sec": round(time.time() - t0, 3)}
        try:
            entry["state"] = self.state()  # joint angles and gripper after the call
        except Exception as e:
            entry["state"] = f"unavailable: {e}"
        if r.image_jpeg and self.trial_dir:
            self.trial_dir.mkdir(parents=True, exist_ok=True)
            img = self.trial_dir / f"{len(self.log):02d}_{name}.jpg"
            img.write_bytes(r.image_jpeg)
            entry["image"] = img.name
        self.log.append(entry)
        print(f"  {name} {args} -> {r.text}", flush=True)
        return r

    def say(self, text: str | None, kind: str = "model_says"):
        """Keep what the model wrote (kind="model_says") or its reasoning summary (kind="model_thinks")."""
        if text and text.strip():
            self.log.append({kind: text.strip()})
            print(f"  {kind.removeprefix('model_')}: {text.strip()}", flush=True)

    # implemented by subclasses
    def state(self) -> dict: ...
    def get_image(self) -> bytes: ...
    def move_to(self, x: float, y: float, z_cm: float) -> None: ...
    def set_gripper(self, value: float) -> None: ...
    def home(self) -> None: ...
    def close(self) -> None: ...


# ---------------------------------------------------------------- real SO-101
class RealRobot(RobotBase):
    def __init__(self, cfg: dict):
        super().__init__(cfg)
        from lerobot.model.kinematics import RobotKinematics
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        rc = cfg["robot"]
        self.robot = SO101Follower(SO101FollowerConfig(port=rc["port"], id=rc["id"]))
        self.robot.connect()
        self.kin = RobotKinematics(str(ROOT / rc["urdf_path"]), "gripper_frame_link", ARM_JOINTS)

        self.cam = open_camera(cfg["camera"])

        calib = json.loads(CALIB_PATH.read_text())
        self.H = np.array(calib["homography"])            # normalized image -> robot (x, y) m
        self.table_z = calib["table_z_m"]                 # gripper tip z when touching table
        self.table_plane = calib.get("table_plane")       # [a, b, c]: table z = a*x + b*y + c (handles tilt)
        self.grasp_R = np.array(calib["grasp_rotation"])  # gripper orientation when pointing down
        self.look = calib.get("look_joints")              # wrist camera: pose for every photo
        self.at_look = False
        self.holding = False                              # gripper closed: carry gently
        self.jaw_offset = jaw_center_offset(self.kin, cfg["motion"]["gripper_open"])

    # --- low level
    def joints(self) -> dict:
        obs = self.robot.get_observation()
        return {k.removesuffix(".pos"): v for k, v in obs.items() if k.endswith(".pos")}

    def _send_smooth(self, target: dict) -> None:
        """Move in small steps so a bad target can't make the arm jump.

        Ease-in/ease-out (no sudden starts or stops), and half speed while the gripper
        is closed: the gripper's grip is weak (torque-limited), so a held object slips
        if the arm jerks.
        """
        rc = self.cfg["robot"]
        cur = self.joints()
        dist = max(abs(target[k] - cur[k]) for k in target)
        max_step = rc["max_step_deg"] / (2 if self.holding and "gripper" not in target else 1)
        steps = max(1, int(1.5 * dist / max_step))  # smoothstep peaks at 1.5x the average speed
        for i in range(1, steps + 1):
            t = i / steps
            a = t * t * (3 - 2 * t)
            self.robot.send_action({f"{k}.pos": cur[k] + a * (target[k] - cur[k]) for k in target})
            time.sleep(1 / rc["control_hz"])
        time.sleep(0.3)

    def pixel_to_robot(self, x: float, y: float) -> tuple[float, float]:
        p = self.H @ np.array([x, y, 1.0])
        return p[0] / p[2], p[1] / p[2]

    def table_z_at(self, x: float, y: float) -> float:
        if self.table_plane:
            a, b, c = self.table_plane
            return a * x + b * y + c
        return self.table_z

    def state(self) -> dict:
        """Joint angles (deg) and gripper (0-100) as the motors report them."""
        return {k: round(v, 1) for k, v in self.joints().items()}

    # --- tools
    def get_image(self) -> bytes:
        if self.look and not self.at_look:
            self._send_smooth(self.look)  # arm joints only; the gripper keeps its state
            time.sleep(0.5)               # let it settle so the photo isn't blurred
            self.at_look = True
        return encode_jpeg(read_frame(self.cam, self.cfg["camera"], flush=5))

    def move_to(self, x: float, y: float, z_cm: float) -> None:
        z_cm = max(z_cm, self.cfg["motion"]["min_z_cm"])
        rx, ry = self.pixel_to_robot(x, y)
        # aim so the point lands in the middle of the open jaws, not under the fixed jaw
        off = self.grasp_R @ self.jaw_offset
        rx, ry = rx - off[0], ry - off[1]
        T = np.eye(4)
        T[:3, :3] = self.grasp_R
        T[:3, 3] = [rx, ry, self.table_z_at(rx, ry) + z_cm / 100]

        cur = self.joints()
        q, err = solve_ik(self.kin, T, np.array([cur[j] for j in ARM_JOINTS]))
        if err > 0.01:
            raise RuntimeError(f"point is out of reach (IK error {err*100:.1f} cm)")
        self._send_smooth(dict(zip(ARM_JOINTS, q.tolist())))
        self.at_look = False

    def set_gripper(self, value: float) -> None:
        self._send_smooth({"gripper": value})
        self.holding = value < self.cfg["motion"]["gripper_open"] / 2

    def home(self) -> None:
        self._send_smooth(self.cfg["motion"]["home_joints_deg"])
        self.at_look = False

    def close(self) -> None:
        """Park at home before the motors switch off, so the arm doesn't drop from wherever it is."""
        try:
            self.home()
        except Exception as e:  # still release everything
            print(f"could not move home before shutdown: {e}")
        self.cam.release()
        self.robot.disconnect()


# ---------------------------------------------------------------- mock (no hardware)
class MockRobot(RobotBase):
    """Fake scene for testing the agent loop and API costs without the arm."""

    def __init__(self, cfg: dict, cube=(300, 500), bowl=(800, 500)):
        super().__init__(cfg)
        self.cube, self.bowl = list(cube), list(bowl)
        self.tip = [500.0, 100.0, 10.0]
        self.gripper_open, self.holding = True, False

    def state(self) -> dict:
        return {"tip": [round(v, 1) for v in self.tip], "gripper_open": self.gripper_open, "holding": self.holding}

    def get_image(self) -> bytes:
        w, h = 1280, 720
        img = np.full((h, w, 3), (120, 170, 210), np.uint8)  # wood-coloured table
        px = lambda p: (int(p[0] / 1000 * w), int(p[1] / 1000 * h))
        cv2.circle(img, px(self.bowl), 110, (150, 150, 150), -1)  # steel bowl
        cv2.circle(img, px(self.bowl), 80, (200, 200, 200), -1)
        c = px(self.cube)  # blue sponge seen from above
        cv2.rectangle(img, (c[0] - 40, c[1] - 30), (c[0] + 40, c[1] + 30), (200, 120, 40), -1)
        t = px(self.tip)
        cv2.circle(img, t, 10, (20, 20, 20), 2)
        return encode_jpeg(img)

    def move_to(self, x, y, z_cm):
        self.tip = [x, y, z_cm]
        if self.holding:
            self.cube = [x, y]

    def set_gripper(self, value):
        closing = value < self.cfg["motion"]["gripper_open"] / 2
        near = np.hypot(self.tip[0] - self.cube[0], self.tip[1] - self.cube[1]) < 30 and self.tip[2] < 3
        if closing:
            self.holding = near
        else:
            self.holding = False
        self.gripper_open = not closing

    def home(self):
        self.move_to(500, 100, 10)

    def cube_in_bowl(self) -> bool:
        return bool((not self.holding) and np.hypot(self.cube[0] - self.bowl[0], self.cube[1] - self.bowl[1]) < 60)

    def close(self):
        pass
