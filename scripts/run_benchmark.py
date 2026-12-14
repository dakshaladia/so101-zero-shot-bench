"""Run the benchmark for one model.

  python scripts/run_benchmark.py --model claude-opus-5-5           # real arm, 10 trials
  python scripts/run_benchmark.py --model gpt-6.3-astra --mock --trials 1

Before each real trial a live view shows where to put the object and bowl; after it, you say
whether the object ended up in the bowl (that's the ground truth, not the model's claim).
Results are appended to results/<model>.jsonl.
"""

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.agents import make_agent  # noqa: E402
from bench.config import ROOT, give_back, load_config, load_positions  # noqa: E402
from bench.robot_tools import MockRobot, RealRobot  # noqa: E402
from scripts.place_objects import guide  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mock", action="store_true", help="fake scene, no hardware")
    ap.add_argument("--trials", type=int)
    ap.add_argument("--start", type=int, default=1, help="first position number (to continue an earlier run)")
    a = ap.parse_args()

    cfg = load_config()
    pos = load_positions(cfg)
    if a.model not in cfg["models"]:
        sys.exit(f"unknown model; choose from: {', '.join(cfg['models'])}")
    agent = make_agent(cfg["models"][a.model])
    n = a.trials or cfg["run"]["trials"]

    out = ROOT / "results" / f"{a.model}{'-mock' if a.mock else ''}.jsonl"
    out.parent.mkdir(exist_ok=True)
    real = None if a.mock else RealRobot(cfg)
    from bench.recorder import Recorder
    rec = Recorder(None if a.mock else cfg.get("record"))
    try:
        for i, cube in enumerate(pos["cube"][a.start - 1:a.start - 1 + n], a.start - 1):
            if a.mock:
                robot = MockRobot(cfg, cube=cube, bowl=pos["bowl"])
            else:
                robot = real
                robot.log = []
                print(f"\nTrial {i+1}/{a.start - 1 + n}: put the object and bowl on their targets, then press Q")
                guide(robot, cfg, cube, pos["bowl"], f"trial {i+1}/{a.start - 1 + n}:")
                robot.home()

            robot.trial_dir = ROOT / "outputs" / "trials" / f"{time.strftime('%Y%m%d-%H%M%S')}_{a.model}_trial{i+1}"
            rec.start(f"{a.model}_trial{i+1}")
            r = agent.run(robot, cfg["run"]["max_steps"])
            rec.stop()
            if a.mock:
                success = robot.cube_in_bowl()
            else:
                robot.home()
                success = input("Is the sponge in the bowl? [y/n] ").strip().lower().startswith("y")

            row = {
                "model": a.model, "trial": i, "cube_pos": cube, "success": success,
                "reported_success": r.reported_success, "tool_calls": r.steps,
                "seconds": round(r.seconds, 1), "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens, "error": r.error,
                "tool_log": robot.log, "video": str(rec.path) if rec.cap else None,
                "photos": str(robot.trial_dir) if robot.trial_dir.exists() else None,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            give_back(out)
            print(f"trial {i+1}: success={success} calls={r.steps} {r.seconds:.0f}s"
                  f"{' error=' + r.error if r.error else ''}")
    finally:
        rec.close()
        if real:
            real.close()
    print(f"saved {out}")


if __name__ == "__main__":
    main()
