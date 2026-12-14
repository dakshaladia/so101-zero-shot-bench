"""Save one photo from the wrist camera (at the look pose) and one from the recording camera.

Writes outputs/snapshot_wrist.jpg and outputs/snapshot_side.jpg, then sends the arm home.
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.config import ROOT, give_back, load_config  # noqa: E402
from bench.robot_tools import RealRobot  # noqa: E402


def main():
    cfg = load_config()
    robot = RealRobot(cfg)
    try:
        out = ROOT / "outputs" / "snapshot_wrist.jpg"
        out.write_bytes(robot.get_image())
        give_back(out)
        print("saved", out)
        rc = cfg.get("record") or {}
        if rc.get("index") is not None:
            cap = cv2.VideoCapture(rc["index"])
            for _ in range(10):  # let exposure settle
                ok, frame = cap.read()
            cap.release()
            if ok:
                side = ROOT / "outputs" / "snapshot_side.jpg"
                cv2.imwrite(str(side), frame)
                give_back(side)
                print("saved", side)
    finally:
        robot.close()


if __name__ == "__main__":
    main()
