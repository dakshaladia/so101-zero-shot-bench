"""Live camera view with the 0-1000 grid models use. Checks that the camera works.

Wrist camera: the real model view comes from the look pose, which calibration saves.
Fixed camera: check that the cube area, the bowl, and the arm's reach all fit in the view.
The grid shows the 0-1000 coordinates models use. Press Q to quit.
"""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import load_config  # noqa: E402
from bench.robot_tools import open_camera, read_frame  # noqa: E402


def main():
    cc = load_config()["camera"]
    cam = open_camera(cc)
    print("Showing what the models see. Press Q to quit.")
    while True:
        try:
            frame = read_frame(cam, cc, flush=0)
        except RuntimeError:
            continue
        h, w = frame.shape[:2]
        for v in range(0, 1001, 250):  # grid in model coordinates
            x, y = int(v / 1000 * (w - 1)), int(v / 1000 * (h - 1))
            cv2.line(frame, (x, 0), (x, h), (0, 255, 0), 1)
            cv2.line(frame, (0, y), (w, y), (0, 255, 0), 1)
            cv2.putText(frame, str(v), (x + 3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
            cv2.putText(frame, str(v), (3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imshow(f"model view ({w}x{h}, eye={cc.get('stereo')})", frame)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
