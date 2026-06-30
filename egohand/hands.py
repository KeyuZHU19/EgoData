from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .config import Config
from .io_utils import VideoMeta, iter_frames, probe

WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
MIDDLE_MCP = 9
TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]

_HIST_BINS = (8, 8)  # H,S histogram for scene-change detection

@dataclass
class HandTrack:
    meta: VideoMeta
    sample_fps: float
    times: np.ndarray          # (N,) seconds
    present: np.ndarray        # (N,2) bool (detected OR coasted through occlusion)
    coasted: np.ndarray        # (N,2) bool (tracked through occlusion, not freshly detected)
    lm: np.ndarray             # (N,2,21,3) normalized image landmarks (x,y in [0,1], z rel)
    world: np.ndarray          # (N,2,21,3) world landmarks (meters, hand-centered)
    handed: np.ndarray         # (N,2) int8: 0 unknown / 1 left / 2 right (raw MediaPipe label)
    score: np.ndarray          # (N,2) detection confidence
    luma: np.ndarray           # (N,) mean luminance
    motion: np.ndarray         # (N,) global frame-diff energy [0..1]
    hist: np.ndarray           # (N, bins) normalized HS histogram

    @property
    def n(self) -> int:
        return len(self.times)

    ego_handedness_flip: bool = True

    def slot_label(self, slot: int) -> str:
        vals = self.handed[self.present[:, slot], slot]
        if len(vals) == 0:
            return "none"
        left = int(np.sum(vals == 1))
        right = int(np.sum(vals == 2))
        is_left = left >= right
        if self.ego_handedness_flip:
            is_left = not is_left
        return "left" if is_left else "right"

def _hand_scale(lm21: np.ndarray) -> float:
    """Reference hand size = wrist->middle-MCP distance (normalized coords)."""
    d = np.linalg.norm(lm21[MIDDLE_MCP, :2] - lm21[WRIST, :2])
    return float(max(d, 1e-3))

def _hs_hist(bgr_small: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, list(_HIST_BINS), [0, 180, 0, 256])
    h = cv2.normalize(h, h).flatten()
    return h.astype(np.float32)

class HandTracker:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        if not os.path.exists(cfg.hand.model_path):
            raise FileNotFoundError(
                f"hand landmarker model not found at {cfg.hand.model_path}. "
                "Run scripts/download_models.sh"
            )
        base = mp_python.BaseOptions(model_asset_path=cfg.hand.model_path)
        opts = mp_vision.HandLandmarkerOptions(
            base_options=base,
            num_hands=cfg.hand.num_hands,
            running_mode=mp_vision.RunningMode.VIDEO,
            min_hand_detection_confidence=cfg.hand.min_detection_confidence,
            min_hand_presence_confidence=cfg.hand.min_presence_confidence,
            min_tracking_confidence=cfg.hand.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    def close(self):
        with contextlib.suppress(Exception):
            self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def track(self, path: str, progress: bool = True) -> HandTrack:
        meta = probe(path)
        mp = self._mp
        times: List[float] = []
        lm_list: List[np.ndarray] = []
        world_list: List[np.ndarray] = []
        present_list: List[np.ndarray] = []
        coasted_list: List[np.ndarray] = []
        handed_list: List[np.ndarray] = []
        score_list: List[np.ndarray] = []
        luma_list: List[float] = []
        motion_list: List[float] = []
        hist_list: List[np.ndarray] = []

        from .tracking import SlotTracker
        src_fps = meta.fps if self.cfg.sample_fps <= 0 else self.cfg.sample_fps
        tracker = SlotTracker(
            n_slots=2, gate=self.cfg.hand.track_gate,
            max_coast=max(1, int(round(self.cfg.hand.track_coast_s * src_fps))),
            use_flow=self.cfg.hand.track_optflow,
        )
        prev_gray = None
        prev_gray_lk = None

        it = iter_frames(path, sample_fps=self.cfg.sample_fps, max_frames=self.cfg.max_frames)
        try:
            from tqdm import tqdm
            if progress:
                approx = int(meta.n_frames / max(1, round(meta.fps / max(self.cfg.sample_fps, 1e-6)))) \
                    if self.cfg.sample_fps > 0 else meta.n_frames
                it = tqdm(it, total=approx, desc=f"track {os.path.basename(path)}", unit="f")
        except Exception:
            pass

        for out_idx, t, frame in it:
            small = cv2.resize(frame, (160, 90))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            luma = float(np.mean(gray))
            if prev_gray is None:
                motion = 0.0
            else:
                motion = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0)
            prev_gray = gray
            hist = _hs_hist(small)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round(t * 1000))
            res = self._landmarker.detect_for_video(mpimg, ts_ms)

            dets = []
            if res.hand_landmarks:
                for hi, hlms in enumerate(res.hand_landmarks):
                    lm21 = np.array([[p.x, p.y, p.z] for p in hlms], dtype=np.float32)
                    if res.hand_world_landmarks and hi < len(res.hand_world_landmarks):
                        w21 = np.array([[p.x, p.y, p.z] for p in res.hand_world_landmarks[hi]],
                                       dtype=np.float32)
                    else:
                        w21 = np.zeros((21, 3), dtype=np.float32)
                    label, sc = 0, 0.0
                    if res.handedness and hi < len(res.handedness):
                        cat = res.handedness[hi][0]
                        label = 1 if cat.category_name.lower().startswith("l") else 2
                        sc = float(cat.score)
                    dets.append({"wrist": lm21[WRIST, :2].copy(), "lm": lm21,
                                 "world": w21, "label": label, "score": sc})

            gray_lk = cv2.cvtColor(cv2.resize(frame, (384, 216)), cv2.COLOR_BGR2GRAY)
            outs = tracker.step(dets, gray=gray_lk, prev_gray=prev_gray_lk)
            prev_gray_lk = gray_lk

            lm_f = np.full((2, 21, 3), np.nan, dtype=np.float32)
            world_f = np.full((2, 21, 3), np.nan, dtype=np.float32)
            present_f = np.zeros(2, dtype=bool)
            coasted_f = np.zeros(2, dtype=bool)
            handed_f = np.zeros(2, dtype=np.int8)
            score_f = np.zeros(2, dtype=np.float32)
            for s, o in enumerate(outs):
                if o.present and o.lm is not None:
                    present_f[s] = True
                    coasted_f[s] = o.coasted
                    lm_f[s] = o.lm
                    if o.world is not None:
                        world_f[s] = o.world
                    handed_f[s] = o.label
                    score_f[s] = o.score

            times.append(t)
            lm_list.append(lm_f)
            world_list.append(world_f)
            present_list.append(present_f)
            coasted_list.append(coasted_f)
            handed_list.append(handed_f)
            score_list.append(score_f)
            luma_list.append(luma)
            motion_list.append(motion)
            hist_list.append(hist)

        return HandTrack(
            meta=meta,
            sample_fps=self.cfg.sample_fps if self.cfg.sample_fps > 0 else meta.fps,
            times=np.asarray(times, dtype=np.float64),
            present=np.asarray(present_list),
            coasted=np.asarray(coasted_list),
            lm=np.asarray(lm_list, dtype=np.float32),
            world=np.asarray(world_list, dtype=np.float32),
            handed=np.asarray(handed_list, dtype=np.int8),
            score=np.asarray(score_list, dtype=np.float32),
            luma=np.asarray(luma_list, dtype=np.float32),
            motion=np.asarray(motion_list, dtype=np.float32),
            hist=np.asarray(hist_list, dtype=np.float32),
        )
