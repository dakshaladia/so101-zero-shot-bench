"""Film each run with an extra webcam, in the background. Saves outputs/videos/<name>.mp4.

Set `record.index` in config.yaml (find it with scripts/probe_cameras.py); `record.index: null` turns it off.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2

from .config import ROOT, give_back


class Recorder:
    def __init__(self, rc: dict | None):
        self.rc = rc or {}
        self.cap = None
        if self.rc.get("index") is not None:
            self.cap = cv2.VideoCapture(self.rc["index"])
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.rc.get("width", 1280))
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.rc.get("height", 720))
            if not self.cap.isOpened():
                print(f"recorder: camera {self.rc['index']} did not open; not recording")
                self.cap = None
        self._thread, self._stop, self.path = None, threading.Event(), None

    def start(self, name: str) -> None:
        if not self.cap:
            return
        self.stop()
        self.path = ROOT / "outputs" / "videos" / f"{time.strftime('%Y%m%d-%H%M%S')}_{name}.mp4"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        fps = float(self.rc.get("fps", 15))
        writer, t_next = None, time.time()
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                continue
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            now = time.time()
            if now >= t_next:  # keep real-time speed: write at a fixed rate
                cv2.putText(frame, time.strftime("%H:%M:%S"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (255, 255, 255), 2)
                writer.write(frame)
                t_next += 1 / fps
                if now - t_next > 1:  # fell behind (camera stalled): resync
                    t_next = now
        if writer:
            writer.release()
            give_back(self.path)
            print(f"  video saved: {self.path}")

    def stop(self) -> None:
        if self._thread:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None

    def close(self) -> None:
        self.stop()
        if self.cap:
            self.cap.release()
