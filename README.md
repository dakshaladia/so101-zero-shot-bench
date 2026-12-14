# SO-101 zero-shot benchmark

One simple task, five frontier models, no training data.

**Task:** pick up the blue sponge and put it in the silver bowl.

![Six sponge trials side by side: Claude Opus 5.5 (top) and GPT-6.3 Astra (bottom), two successes and one fail each, 2x speed](docs/sponge_collage.gif)

*Top: Claude Opus 5.5. Bottom: GPT-6.3 Astra. Both scored 3/5 on the sponge. Made with `scripts/make_collage.py`.*

Objects: half a blue kitchen sponge (about 7 x 5 cm, 2.5 cm thick) and a small steel bowl. Place the
sponge with its short side across the jaws (the tools can't rotate the wrist); being soft, it forgives
a grasp that is a little off-center. (Earlier tries with a sticky-note pad and a shiny metal cylinder
slipped out of the plastic jaws.)

Each model sees the table through the wrist camera and controls the arm only through the same 6 tools.
The camera rides on the gripper, so `get_image()` first moves the arm to a fixed look pose: every photo
has the same viewpoint, which keeps one calibration valid.

## Models

| Model | Provider | Model ID |
|---|---|---|
| Claude Opus 5.5 | Anthropic | `claude-opus-5-5` |
| GPT-6.3 Astra | OpenAI | `gpt-6.3-astra` |
| Gemini 4 Neon (skipped for now) | Google | `gemini-4-neon` (verify) |
| Gemini Robotics ER 2 | Google | `gemini-robotics-er-2-preview` |
| Qwen4-35B-A3B (skipped for now) | Alibaba (via Fireworks) | `accounts/fireworks/models/qwen4-35b-a3b` |

## Tools (identical for every model)

| Tool | What it does |
|---|---|
| `get_image()` | Moves to the look pose and returns a photo of the table from above |
| `move_to(x, y, z_cm)` | Moves the gripper tip above image point (x, y), given as 0–1000 normalized coords, at a height in cm |
| `open_gripper()` / `close_gripper()` | Opens or closes the gripper |
| `home()` | Moves to a safe pose |
| `task_complete(success, note)` | The model says it's done |

Models point in image coordinates, and calibration converts those to robot coordinates. No model has to guess metric positions.

## Setup

```bash
conda activate /Users/<you>/conda/envs/lerobot   # env with LeRobot + placo
pip install -r requirements.txt
```

SO-101 URDF: copy `Simulation/SO101/` (`so101_new_calib.urdf` and its `assets/` folder) from the
[SO-ARM100 repo](https://github.com/TheRobotStudio/SO-ARM100) into `assets/so101/`.

API keys: set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` and `FIREWORKS_API_KEY` in your shell (see `.env.example`).

**Camera:** the wrist camera is OpenCV `camera.index` in `config.yaml`. Find it with
`python scripts/probe_cameras.py` (saves one photo per index to `outputs/probe/`); the number can change when cameras
are plugged in or out. A fixed camera on a stand also works: set `camera.mount: fixed`.

**RealSense on macOS** (`camera.type: realsense`, optional): the camera needs root, so run any script that uses it as
`sudo -E ~/conda/envs/lerobot/bin/python scripts/<script>.py`. `-E` keeps your API keys; files the
scripts write are handed back to your user. Close other camera apps first. If it fails with
"failed to set power state", unplug the camera, plug it into a different USB port, and try again.
Check the camera alone with `scripts/test_realsense.py`.

## Steps

| # | Command | Done when |
|---|---|---|
| 1 | `lerobot-calibrate --robot.type=so101_follower --robot.port=... --robot.id=my_follower` | Motors calibrated |
| 2 | Edit `config.yaml` (port, id, camera index, home pose) | — |
| 3 | `python scripts/preview_camera.py` | Camera works (Q to quit) |
| 4 | Put 6–8 coins or paper dots on the table, then `python scripts/calibrate_camera.py` (see its on-screen steps) | Reprojection error < 1 cm |
| 5 | `python scripts/scripted_pick.py` | 9 of 10 hand-clicked picks succeed |
| 6 | `python scripts/run_benchmark.py --model claude-opus-5-5 --mock --trials 1` | Agent loop works on the fake scene |
| 7 | `python scripts/run_benchmark.py --model <name>` for each model | 10 real trials logged |
| 8 | `python scripts/summarize.py` | Results table |

## Fair comparison rules

- Same system prompt, task text and tools for every model (`bench/agents/__init__.py`)
- Same 10 object positions (`positions.yaml`), look pose and lighting
- Max 25 tool calls per trial
- Success is judged by you, not by the model's `task_complete` claim
- No model fallback: a refusal or API error counts as a failed trial

## Layout

```
bench/robot_tools.py   tools, real SO-101 driver, mock scene
bench/agents/          one adapter per API (Claude, OpenAI-style, Gemini)
scripts/               calibrate, scripted test, benchmark, summary
results/               current version's runs, one JSONL per model (not committed)
results/v1/            frozen v1 runs: sponge/ and cylinder/ (git tag v1)
```
