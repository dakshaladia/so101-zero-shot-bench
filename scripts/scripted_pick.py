"""Check the robot without any model: click the object, then the bowl, and the arm runs a fixed pick and place.

If this doesn't work 9/10 times, fix calibration/IK before benchmarking models.
Use --mock to try it without hardware.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.config import ROOT, give_back, load_config  # noqa: E402
from bench.robot_tools import MockRobot, RealRobot, read_frame  # noqa: E402


def click_points(jpeg: bytes, n: int) -> list:
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    pts = []
    cv2.namedWindow("click object, then bowl")
    cv2.setMouseCallback("click object, then bowl",
                         lambda e, x, y, *_: pts.append((x / w * 1000, y / h * 1000)) if e == cv2.EVENT_LBUTTONDOWN else None)
    while len(pts) < n:
        cv2.imshow("click object, then bowl", img)
        cv2.waitKey(30)
    cv2.destroyAllWindows()
    return pts


def run_once(robot, cfg, a, snaps):
    """One pick and place from your two clicks. Returns (clicks, error or None)."""
    safe = cfg["motion"]["safe_z_cm"]
    robot.call("home", {})
    (cx, cy), (bx, by) = click_points(robot.call("get_image", {}).image_jpeg, 2)
    plan = [
        ("open_gripper", {}),
        ("move_to", {"x": cx, "y": cy, "z_cm": safe}),
        ("move_to", {"x": cx, "y": cy, "z_cm": 0.5}),
        ("close_gripper", {}),
        ("move_to", {"x": cx, "y": cy, "z_cm": safe}),
        ("move_to", {"x": bx, "y": by, "z_cm": safe}),
        ("move_to", {"x": bx, "y": by, "z_cm": a.drop_cm}),  # lower before letting go
        ("open_gripper", {}),
        ("home", {}),
    ]
    snaps.mkdir(parents=True, exist_ok=True)
    for f in snaps.glob("*.jpg"):
        f.unlink()
    for step, (name, args) in enumerate(plan, 1):
        r = robot.call(name, args)
        print(f"  {name:14s} {args} -> {r.text}")
        if not a.mock:  # wrist-camera photo after each step, to see how a grasp goes
            out = snaps / f"{step}_{name}.jpg"
            cv2.imwrite(str(out), read_frame(robot.cam, cfg["camera"], flush=5))
            give_back(out)
        if r.text.startswith("Error"):
            robot.call("home", {})
            return [[cx, cy], [bx, by]], r.text
    return [[cx, cy], [bx, by]], None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--pos", default="5", help="position numbers from positions.yaml, e.g. 5,4,6,8,2 (one run each)")
    ap.add_argument("--drop-cm", type=float, default=6.0, help="height above the table to release over the bowl")
    a = ap.parse_args()
    cfg = load_config()
    robot = MockRobot(cfg) if a.mock else RealRobot(cfg)
    from bench.config import load_positions
    pos = load_positions(cfg)
    runs = [int(p) for p in a.pos.split(",")]
    out = ROOT / "results" / "scripted_pick.jsonl"
    wins = 0
    from bench.recorder import Recorder
    rec = Recorder(None if a.mock else cfg.get("record"))
    try:
        for k, pi in enumerate(runs, 1):
            print(f"\nRun {k}/{len(runs)} (position {pi})")
            if not a.mock:
                from scripts.place_objects import guide
                print("Put the object and bowl on their targets, then press Q.")
                guide(robot, cfg, pos["cube"][pi - 1], pos["bowl"], f"run {k}/{len(runs)}, position {pi}:")
            rec.start(f"scripted_pos{pi}_run{k}")
            clicks, err = run_once(robot, cfg, a, ROOT / "outputs" / "pick_steps" / f"run{k}")
            rec.stop()
            if a.mock:
                ok = robot.cube_in_bowl()
            else:
                ok = input("Is the object in the bowl? [y/n] ").strip().lower().startswith("y")
            wins += ok
            row = {"run": k, "position": pi, "clicks": clicks, "drop_cm": a.drop_cm, "success": ok,
                   "error": err, "video": str(rec.path) if rec.cap else None,
                   "time": time.strftime("%Y-%m-%d %H:%M:%S")}
            if not a.mock:
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
                give_back(out)
            print(f"  -> {'success' if ok else 'miss'}   ({wins}/{k} so far)")
    finally:
        rec.close()
        robot.close()
    print(f"\nScripted pick: {wins}/{len(runs)} in the bowl. Photos: outputs/pick_steps/run<N>/")


if __name__ == "__main__":
    main()
