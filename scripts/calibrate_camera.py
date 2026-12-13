"""Map camera pixels to robot table coordinates. Redo it if the camera or look pose changes.

Before you start: put 6-8 small flat markers (coins, paper dots) on the table,
spread over the work area, within ~30 cm of the arm base.

  python scripts/calibrate_camera.py      # add "sudo -E" only for a RealSense

Wrist camera (camera.mount: wrist):
  1. Torque turns off. Hold the arm up so the camera looks straight down and all
     markers are in view. Press L to save this as the look pose.
  2. The arm holds still while a photo is taken. Keep a hand on it.
  3. Click each marker in the photo. Press ENTER when done (U = undo).
  4. Torque turns off again. For each marker shown in green, touch it with the
     gripper tip (gripper pointing down), then press SPACE (S = skip).
Fixed camera (camera.mount: fixed): in step 1, move the arm out of view and press L.

Saves calibration/camera_to_robot.json (homography, table height, grasp orientation, look pose).
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import ROOT, give_back, load_config  # noqa: E402
from bench.robot_tools import ARM_JOINTS, CALIB_PATH, open_camera, read_frame  # noqa: E402

GREEN, GRAY, RED, WIN = (0, 255, 0), (160, 160, 160), (0, 0, 255), "cam"


def label(img, text):
    cv2.putText(img, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)


def draw_markers(img, pts, current=None):
    for i, (u, v) in enumerate(pts):
        c = RED if current is None else GREEN if i == current else GRAY
        cv2.circle(img, (u, v), 10, c, 2)
        cv2.putText(img, str(i + 1), (u + 12, v - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)


def hold_pose(robot):
    """Turn torque on without a jump: first set the goal to where the arm already is."""
    obs = robot.get_observation()
    robot.bus.sync_write("Goal_Position", {k.removesuffix(".pos"): v for k, v in obs.items() if k.endswith(".pos")})
    robot.bus.enable_torque()


def main():
    cfg = load_config()
    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    rc, cc = cfg["robot"], cfg["camera"]
    wrist = cc.get("mount", "fixed") == "wrist"
    robot = SO101Follower(SO101FollowerConfig(port=rc["port"], id=rc["id"]))
    robot.connect()
    kin = RobotKinematics(str(ROOT / rc["urdf_path"]), "gripper_frame_link", ARM_JOINTS)
    cam = open_camera(cc)
    cv2.namedWindow(WIN)
    clicks = []
    cv2.setMouseCallback(WIN, lambda e, x, y, *_: clicks.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    img_pts, rob_pts, rots = [], [], []

    try:
        # 1. look pose
        robot.bus.disable_torque()
        print("Step 1: motors are OFF. Hold the arm so the camera looks straight down at all markers, press L."
              if wrist else "Step 1: move the arm out of the camera view, then press L.")
        while True:
            frame = read_frame(cam, cc, flush=0)
            label(frame, "1: aim straight down at all markers, L" if wrist else "1: arm out of view, L")
            cv2.imshow(WIN, frame)
            if cv2.waitKey(30) & 0xFF == ord("l"):
                break
        obs = robot.get_observation()
        look = {j: float(obs[f"{j}.pos"]) for j in ARM_JOINTS}

        # 2. photo at the look pose, arm held by the motors
        print("Step 2: motors ON, holding the pose for the photo. Keep a hand on the arm.")
        hold_pose(robot)
        time.sleep(1.0)
        photo = read_frame(cam, cc, flush=5)
        h, w = photo.shape[:2]

        # 3. click the markers
        print("Step 3: click each marker in the photo, then press ENTER.")
        clicks.clear()
        while True:
            img = photo.copy()
            draw_markers(img, clicks)
            label(img, f"3: click markers ({len(clicks)}), ENTER=done, U=undo")
            cv2.imshow(WIN, img)
            k = cv2.waitKey(30) & 0xFF
            if k == ord("u") and clicks:
                clicks.pop()
            if k in (13, 10) and len(clicks) >= 4:
                break
        pix = list(clicks)

        # 4. touch each marker with the tip
        robot.bus.disable_torque()
        print("Step 4: motors OFF, hold the arm. Touch each green marker with the tip, press SPACE.")
        for i, (u, v) in enumerate(pix):
            while True:
                img = photo.copy()
                draw_markers(img, pix, current=i)
                label(img, f"4: touch marker {i + 1}/{len(pix)}, SPACE (S=skip)")
                cv2.imshow(WIN, img)
                k = cv2.waitKey(30) & 0xFF
                if k in (ord(" "), ord("s")):
                    break
            if k == ord("s"):
                continue
            obs = robot.get_observation()
            T = kin.forward_kinematics(np.array([obs[f"{j}.pos"] for j in ARM_JOINTS]))
            img_pts.append([u / w * 1000, v / h * 1000])
            rob_pts.append(T[:3, 3].tolist())
            rots.append(T[:3, :3])
            print(f"  marker {i + 1}: robot=({T[0,3]:.3f}, {T[1,3]:.3f}, {T[2,3]:.3f}) m")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        robot.disconnect()
        print("Motors are off: lower the arm gently.")

    if len(img_pts) < 4:
        sys.exit("Need at least 4 markers.")
    rob = np.array(rob_pts)
    H, _ = cv2.findHomography(np.array(img_pts), rob[:, :2])
    pred = cv2.perspectiveTransform(np.array(img_pts, dtype=np.float64)[None], H)[0]
    err_cm = np.linalg.norm(pred - rob[:, :2], axis=1) * 100
    print(f"Reprojection error: mean {err_cm.mean():.2f} cm, max {err_cm.max():.2f} cm")
    for i in np.argsort(-err_cm)[:2]:
        if err_cm[i] > 1.5:
            print(f"  point {i + 1} is off by {err_cm[i]:.1f} cm (touch it more carefully next time)")

    CALIB_PATH.parent.mkdir(exist_ok=True)
    CALIB_PATH.write_text(json.dumps({
        "homography": H.tolist(),
        "table_z_m": float(rob[:, 2].mean()),
        "grasp_rotation": np.mean(rots, axis=0).tolist(),  # average of the pointing-down poses
        "look_joints": look if wrist else None,
        "image_size": [w, h],
        "points": {"image": img_pts, "robot": rob_pts},
    }, indent=2))
    give_back(CALIB_PATH)
    print(f"Saved {CALIB_PATH}")


if __name__ == "__main__":
    main()
