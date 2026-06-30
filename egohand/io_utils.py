from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

@dataclass
class VideoMeta:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0

def probe(path: str) -> VideoMeta:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    meta = VideoMeta(
        path=path,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return meta

def iter_frames(
    path: str,
    sample_fps: float = 0.0,
    max_frames: int = 0,
) -> Iterator[Tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    stride = 1 if sample_fps <= 0 else max(1, int(round(src_fps / sample_fps)))
    raw_idx = 0
    out_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw_idx % stride == 0:
            t = raw_idx / src_fps
            yield out_idx, t, frame
            out_idx += 1
            if max_frames and out_idx >= max_frames:
                break
        raw_idx += 1
    cap.release()

def read_frame_at(path: str, time_s: float) -> Optional[np.ndarray]:
    """Random-access read of a single BGR frame nearest to ``time_s``."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, time_s * 1000.0)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None

class VideoWriter:
    """Thin wrapper that lazily opens an mp4 writer once the first frame size is known."""

    def __init__(self, path: str, fps: float):
        self.path = path
        self.fps = fps
        self._w = None

    def write(self, bgr: np.ndarray):
        if self._w is None:
            h, w = bgr.shape[:2]
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._w = cv2.VideoWriter(self.path, fourcc, self.fps, (w, h))
        self._w.write(bgr)

    def close(self):
        if self._w is not None:
            self._w.release()
            self._w = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

class NumpyJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return super().default(o)

def ffmpeg_h264(path: str, crf: int = 24) -> bool:
    """Re-encode an mp4 to H.264 in place (smaller, portable). No-op if ffmpeg absent."""
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        return False
    tmp = path + ".h264.mp4"
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path,
                        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-an", tmp], check=True)
        os.replace(tmp, path)
        return True
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        return False

def save_json(obj, path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, cls=NumpyJSONEncoder)
