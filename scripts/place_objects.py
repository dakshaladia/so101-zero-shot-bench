"""Live placement guide: the arm goes to the look pose and shows where the object and bowl go.

  python scripts/place_objects.py            # object at position 1
  python scripts/place_objects.py 4          # object at position 4 (from positions.yaml)

Move the object and the bowl until they sit on their drawn targets, then press Q
(in the window, or type q + Enter in the terminal). The arm then parks at home.
"""

import select
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import ROOT, load_config  # noqa: E402
from bench.robot_tools import RealRobot, read_frame  # noqa: E402


def draw_targets(frame, obj, bowl, label=""):
    h, w = frame.shape[:2]
    P = lambda p: (int(p[0] / 1000 * w), int(p[1] / 1000 * h))
    (ox, oy), (bx, by) = P(obj), P(bowl)
    cv2.rectangle(frame, (ox - 22, oy - 22), (ox + 22, oy + 22), (255, 120, 0), 2)
    cv2.drawMarker(frame, (ox, oy), (255, 120, 0), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(frame, "object", (ox - 30, oy - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 0), 2)
    cv2.circle(frame, (bx, by), 55, (0, 200, 255), 2)
    cv2.drawMarker(frame, (bx, by), (0, 200, 255), cv2.MARKER_CROSS, 16, 2)
    cv2.putText(frame, "bowl", (bx - 25, by - 62), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, f"{label}  center each one on its cross, then Q", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, f"{label}  center each one on its cross, then Q", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return frame


def guide(robot, cfg, obj, bowl, label="") -> None:
    """Show the live look-pose view with targets until Q."""
    robot.call("get_image", {})  # moves to the look pose
    win = "place objects"
    cv2.namedWindow(win)
    cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
    while True:
        frame = read_frame(robot.cam, cfg["camera"], flush=0)
        cv2.imshow(win, draw_targets(frame, obj, bowl, label))
        k = cv2.waitKey(30) & 0xFF
        typed = select.select([sys.stdin], [], [], 0)[0] and sys.stdin.readline().strip().lower()
        if k == ord("q") or typed == "q":
            break
    cv2.destroyWindow(win)
    cv2.waitKey(1)


def main():
    cfg = load_config()
    pos = yaml.safe_load((ROOT / cfg["run"]["positions_file"]).read_text())
    i = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    robot = RealRobot(cfg)
    try:
        guide(robot, cfg, pos["cube"][i - 1], pos["bowl"], f"position {i}:")
    finally:
        robot.close()


if __name__ == "__main__":
    main()
