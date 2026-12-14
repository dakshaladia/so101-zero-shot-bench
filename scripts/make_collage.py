"""Tile several trial videos into one collage video that plays them side by side.

    python3 scripts/make_collage.py            # writes outputs/collage/sponge_collage.mp4

Each tile gets a label. Clips play at SPEED x; a clip that ends early holds its last frame
with its result. The final file is re-encoded to H.264 so LinkedIn and phones play it.
"""

import subprocess
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "outputs" / "videos"
OUT = ROOT / "outputs" / "collage"
SPEED = 2          # 2x real time
FPS = 15           # source fps
TW, TH = 640, 480  # tile size
TITLE_H = 70

# (file, label, success) - rows: Claude, GPT; columns: success, success, fail
TILES = [
    ("20261213-190934_claude-opus-5-5_trial4.mp4", "Claude Opus 5.5 - trial 4", True),
    ("20261213-191048_claude-opus-5-5_trial5.mp4", "Claude Opus 5.5 - trial 5", True),
    ("20261213-190539_claude-opus-5-5_trial2.mp4", "Claude Opus 5.5 - trial 2", False),
    ("20261213-170257_gpt-6.3-astra_trial1.mp4", "GPT-6.3 Astra - trial 1", True),
    ("20261213-170833_gpt-6.3-astra_trial4.mp4", "GPT-6.3 Astra - trial 4", True),
    ("20261213-170428_gpt-6.3-astra_trial2.mp4", "GPT-6.3 Astra - trial 2", False),
]
COLS = 3
TITLE = "Frontier models controlling a robot arm, zero-shot  |  2x speed"
FONT = cv2.FONT_HERSHEY_SIMPLEX


def read_all(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (TW, TH)))
    cap.release()
    return frames


def label(img, text, ok=None, done=False):
    cv2.rectangle(img, (0, TH - 44), (TW, TH), (0, 0, 0), -1)
    cv2.putText(img, text, (14, TH - 14), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    if done:
        tag, color = ("SUCCESS", (80, 200, 80)) if ok else ("FAIL", (60, 60, 230))
        (w, _), _ = cv2.getTextSize(tag, FONT, 0.9, 2)
        cv2.putText(img, tag, (TW - w - 14, TH - 13), FONT, 0.9, color, 2, cv2.LINE_AA)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clips = [(read_all(VID / f)[::SPEED], text, ok) for f, text, ok in TILES]
    n = max(len(c) for c, _, _ in clips) + FPS * 2  # hold 2 s at the end
    rows = (len(clips) + COLS - 1) // COLS
    W, H = COLS * TW, rows * TH + TITLE_H
    raw = OUT / "collage_raw.mp4"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(n):
        canvas = np.zeros((H, W, 3), np.uint8)
        cv2.putText(canvas, TITLE, (20, 46), FONT, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
        for k, (frames, text, ok) in enumerate(clips):
            done = i >= len(frames)
            tile = frames[min(i, len(frames) - 1)].copy()
            if done:
                tile = (tile * 0.6).astype(np.uint8)
            label(tile, text, ok, done)
            r, c = divmod(k, COLS)
            canvas[TITLE_H + r * TH:TITLE_H + (r + 1) * TH, c * TW:(c + 1) * TW] = tile
        vw.write(canvas)
    vw.release()
    final = OUT / "sponge_collage.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(final)], check=True)
    raw.unlink()
    print(f"{final}  {n / FPS:.0f} s  {W}x{H}")


if __name__ == "__main__":
    main()
