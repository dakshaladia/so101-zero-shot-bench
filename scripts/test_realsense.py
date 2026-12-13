"""Minimal RealSense color test, without LeRobot's driver. Helps find the cause of crashes.

  sudo ~/conda/envs/lerobot/bin/python scripts/test_realsense.py            # 640x480 @ 15 fps
  sudo ~/conda/envs/lerobot/bin/python scripts/test_realsense.py 1280 720 15

Saves outputs/realsense_test.jpg on success.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import give_back  # noqa: E402

w, h, fps = (int(a) for a in sys.argv[1:4]) if len(sys.argv) >= 4 else (640, 480, 15)

print("1. looking for devices...", flush=True)
ctx = rs.context()
devs = list(ctx.query_devices())
if not devs:
    sys.exit("No RealSense found. Check the cable, and run with sudo.")
d = devs[0]
print(f"   {d.get_info(rs.camera_info.name)}  serial={d.get_info(rs.camera_info.serial_number)}  "
      f"usb={d.get_info(rs.camera_info.usb_type_descriptor)}", flush=True)

print(f"2. starting color stream {w}x{h} @ {fps} fps...", flush=True)
pipe, cfg = rs.pipeline(), rs.config()
cfg.enable_device(d.get_info(rs.camera_info.serial_number))
cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
pipe.start(cfg)

print("3. reading frames...", flush=True)
try:
    for _ in range(30):  # let auto-exposure settle
        frames = pipe.wait_for_frames(5000)
    img = np.asanyarray(frames.get_color_frame().get_data())
    out = Path(__file__).resolve().parent.parent / "outputs" / "realsense_test.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    give_back(out)
    print(f"OK: got a {img.shape[1]}x{img.shape[0]} color frame -> {out}")
finally:
    pipe.stop()
