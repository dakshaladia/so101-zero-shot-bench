"""Save one frame from each OpenCV camera, to see which index is which.

  python scripts/probe_cameras.py        # no sudo needed

Writes outputs/probe/cam<i>.jpg and prints each camera's size.
"""

from pathlib import Path

import cv2

out = Path(__file__).resolve().parent.parent / "outputs" / "probe"
out.mkdir(parents=True, exist_ok=True)
for i in range(5):
    cap = cv2.VideoCapture(i)
    if not cap.isOpened():
        print(f"index {i}: none")
        continue
    for _ in range(15):  # let exposure settle
        cap.read()
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(str(out / f"cam{i}.jpg"), frame)
        print(f"index {i}: {frame.shape[1]}x{frame.shape[0]} -> {out / f'cam{i}.jpg'}")
    else:
        print(f"index {i}: opened but no frame")
    cap.release()
