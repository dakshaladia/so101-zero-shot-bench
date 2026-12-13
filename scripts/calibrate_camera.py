"""Map camera pixels to robot table coordinates. Run once, and again if the camera moves.

1. Torque turns off, so you can move the arm by hand.
2. Hold the gripper pointing straight down with its tip touching the table.
3. Press SPACE: a photo is taken, then you click the gripper tip in the photo.
4. Repeat at 6+ spread-out points across the work area. Press Q when done.

Saves calibration/camera_to_robot.json (homography, table height, grasp orientation).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import ROOT, give_back, load_config  # noqa: E402
from bench.robot_tools import ARM_JOINTS, CALIB_PATH, open_camera, read_frame  # noqa: E402


def main():
    cfg = load_config()
    from lerobot.model.kinematics import RobotKinematics
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    rc, cc = cfg["robot"], cfg["camera"]
    robot = SO101Follower(SO101FollowerConfig(port=rc["port"], id=rc["id"]))
    robot.connect()
    robot.bus.disable_torque()
    kin = RobotKinematics(str(ROOT / rc["urdf_path"]), "gripper_frame_link", ARM_JOINTS)
    cam = open_camera(cc)

    img_pts, rob_pts, rots = [], [], []
    click = []
    cv2.namedWindow("cam")
    cv2.setMouseCallback("cam", lambda e, x, y, *_: click.append((x, y)) if e == cv2.EVENT_LBUTTONDOWN else None)
    print("Move the tip to a point, then press SPACE. Press Q when you have 6+ points.")

    while True:
        try:
            frame = read_frame(cam, cc, flush=0)  # same eye crop the models see
        except RuntimeError:
            continue
        cv2.putText(frame, f"points: {len(img_pts)}  SPACE=capture  Q=finish", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("cam", frame)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k != ord(" "):
            continue

        obs = robot.get_observation()
        q = np.array([obs[f"{j}.pos"] for j in ARM_JOINTS])
        T = kin.forward_kinematics(q)
        click.clear()
        still = frame.copy()
        print("  click the gripper tip in the image...")
        while not click:
            cv2.imshow("cam", still)
            cv2.waitKey(30)
        u, v = click[0]
        h, w = still.shape[:2]
        img_pts.append([u / w * 1000, v / h * 1000])
        rob_pts.append(T[:3, 3].tolist())
        rots.append(T[:3, :3])
        print(f"  point {len(img_pts)}: image=({img_pts[-1][0]:.0f},{img_pts[-1][1]:.0f}) "
              f"robot=({T[0,3]:.3f},{T[1,3]:.3f},{T[2,3]:.3f}) m")

    cam.release()
    cv2.destroyAllWindows()
    robot.disconnect()
    if len(img_pts) < 4:
        sys.exit("Need at least 4 points.")

    rob = np.array(rob_pts)
    H, _ = cv2.findHomography(np.array(img_pts), rob[:, :2])
    pred = cv2.perspectiveTransform(np.array(img_pts, dtype=np.float64)[None], H)[0]
    err_cm = np.linalg.norm(pred - rob[:, :2], axis=1) * 100
    print(f"Reprojection error: mean {err_cm.mean():.2f} cm, max {err_cm.max():.2f} cm")

    CALIB_PATH.parent.mkdir(exist_ok=True)
    CALIB_PATH.write_text(json.dumps({
        "homography": H.tolist(),
        "table_z_m": float(rob[:, 2].mean()),
        "grasp_rotation": np.mean(rots, axis=0).tolist(),  # average of the pointing-down poses
        "points": {"image": img_pts, "robot": rob_pts},
    }, indent=2))
    give_back(CALIB_PATH)
    print(f"Saved {CALIB_PATH}")


if __name__ == "__main__":
    main()
