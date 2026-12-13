"""Grab one RealSense color frame, using the same camera code as the benchmark.

  sudo -E ~/conda/envs/lerobot/bin/python scripts/test_realsense.py

If no frames arrive, the camera is reset once and retried.
Saves outputs/realsense_test.jpg on success.
"""

import sys
from pathlib import Path

import cv2
import pyrealsense2 as rs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import give_back, load_config  # noqa: E402
from bench.robot_tools import RealSenseCam  # noqa: E402

cc = load_config()["camera"]

devs = list(rs.context().query_devices())
if not devs:
    sys.exit("No RealSense found. Check the cable, and run with sudo.")
for d in devs:
    print(f"found {d.get_info(rs.camera_info.name)}  serial={d.get_info(rs.camera_info.serial_number)}  "
          f"usb={d.get_info(rs.camera_info.usb_type_descriptor)}", flush=True)

print(f"starting color {cc['width']}x{cc['height']} @ {cc['fps']} fps...", flush=True)
cam = RealSenseCam(cc)
try:
    img = cam.read()
    out = Path(__file__).resolve().parent.parent / "outputs" / "realsense_test.jpg"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), img)
    give_back(out)
    print(f"OK: got a {img.shape[1]}x{img.shape[0]} color frame -> {out}")
finally:
    cam.release()
