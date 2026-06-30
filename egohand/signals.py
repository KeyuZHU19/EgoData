from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import Config
from .hands import HandTrack, WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP, TIPS

ABSENT, IDLE, REACH, GRASP, TRANSPORT, MANIPULATE, RELEASE = range(7)
STATE_NAMES = {
    ABSENT: "absent", IDLE: "idle", REACH: "reach", GRASP: "grasp",
    TRANSPORT: "transport", MANIPULATE: "manipulate", RELEASE: "release",
}
STATE_VERB = {
    ABSENT: "no hand", IDLE: "rest", REACH: "reach for",
    GRASP: "grasp", TRANSPORT: "move", MANIPULATE: "manipulate", RELEASE: "release",
}

@dataclass
class Signals:
    times: np.ndarray            # (N,)
    fps: float
    present: np.ndarray          # (N,2) bool
    wrist: np.ndarray            # (N,2,2) interpolated wrist (x,y) in [0,1]
    speed: np.ndarray            # (N,2) wrist speed (frac of frame width / s)
    pinch: np.ndarray            # (N,2) thumb-index distance / hand scale
    openness: np.ndarray         # (N,2) mean fingertip-wrist distance / hand scale
    scale: np.ndarray            # (N,2) hand scale (proxy for proximity)
    closed: np.ndarray           # (N,2) bool grasp aperture closed (hysteresis)
    state: np.ndarray            # (N,2) int primitive state per slot
    activity: np.ndarray         # (N,) scalar manipulation intensity in [0,1]
    luma: np.ndarray             # (N,)
    motion: np.ndarray           # (N,)
    hist: np.ndarray             # (N, bins) HS histogram (for scene-change detection)

    @property
    def n(self) -> int:
        return len(self.times)

    def dominant_slot(self) -> int:
        """Slot with the most active-manipulation frames."""
        act = np.sum((self.state == GRASP) | (self.state == TRANSPORT) |
                     (self.state == MANIPULATE), axis=0)
        return int(np.argmax(act)) if act.sum() else 0

def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1 or len(x) < 3:
        return x
    k = np.ones(win) / win
    return np.convolve(x, k, mode="same")

def _interp_gaps(present: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Linearly interpolate over short missing spans along axis 0."""
    out = vals.copy()
    n = len(present)
    idx = np.where(present)[0]
    if len(idx) == 0:
        return out
    for c in range(vals.shape[1]):
        out[:, c] = np.interp(np.arange(n), idx, vals[idx, c])
    return out

def compute(track: HandTrack, cfg: Config) -> Signals:
    n = track.n
    fps = track.sample_fps
    dt = 1.0 / fps
    win = max(1, int(round(cfg.signal.smooth_window_s * fps)))

    wrist = np.zeros((n, 2, 2), dtype=np.float32)
    pinch = np.full((n, 2), np.nan, dtype=np.float32)
    openness = np.full((n, 2), np.nan, dtype=np.float32)
    scale = np.full((n, 2), np.nan, dtype=np.float32)

    for s in range(2):
        for i in range(n):
            if not track.present[i, s]:
                continue
            lm = track.lm[i, s]
            sc = float(max(np.linalg.norm(lm[MIDDLE_MCP, :2] - lm[WRIST, :2]), 1e-3))
            scale[i, s] = sc
            wrist[i, s] = lm[WRIST, :2]
            pinch[i, s] = float(np.linalg.norm(lm[THUMB_TIP, :2] - lm[INDEX_TIP, :2]) / sc)
            tip_d = np.mean([np.linalg.norm(lm[t, :2] - lm[WRIST, :2]) for t in TIPS])
            openness[i, s] = float(tip_d / sc)

    wrist_i = wrist.copy()
    for s in range(2):
        wrist_i[:, s, :] = _interp_gaps(track.present[:, s], wrist[:, s, :])

    speed = np.zeros((n, 2), dtype=np.float32)
    for s in range(2):
        dx = np.gradient(_smooth(wrist_i[:, s, 0], win)) / dt
        dy = np.gradient(_smooth(wrist_i[:, s, 1], win)) / dt
        speed[:, s] = np.sqrt(dx * dx + dy * dy)
        speed[~track.present[:, s], s] = 0.0

    pinch_s = pinch.copy()
    for s in range(2):
        valid = ~np.isnan(pinch[:, s])
        if valid.any():
            pinch_s[:, s] = _interp_gaps(valid, pinch[:, s:s + 1].astype(np.float32))[:, 0]
    closed = np.zeros((n, 2), dtype=bool)
    for s in range(2):
        vals = pinch[~np.isnan(pinch[:, s]), s]
        if len(vals) < 5:
            continue
        p10, p35, p65, p90 = np.percentile(vals, [10, 35, 65, 90])
        spread = p90 - p10
        if spread < 0.12:
            closed[:, s] = (np.nanmedian(vals) < 0.55) & track.present[:, s]
            continue
        close_t = float(np.clip(p35, 0.20, cfg.signal.pinch_close_ratio))
        open_t = float(np.clip(max(p65, close_t + 0.12), close_t + 0.12, cfg.signal.pinch_open_ratio))
        c = False
        for i in range(n):
            p = pinch_s[i, s]
            if np.isnan(p):
                closed[i, s] = c
                continue
            if c and p > open_t:
                c = False
            elif (not c) and p < close_t:
                c = True
            closed[i, s] = c

    state = np.full((n, 2), ABSENT, dtype=np.int8)
    for s in range(2):
        for i in range(n):
            if not track.present[i, s]:
                state[i, s] = ABSENT
                continue
            moving = speed[i, s] > cfg.signal.move_speed_thresh
            still = speed[i, s] < cfg.signal.still_speed_thresh
            is_closed = closed[i, s]
            was_closed = closed[i - 1, s] if i > 0 else False
            if is_closed and not was_closed:
                state[i, s] = GRASP
            elif was_closed and not is_closed:
                state[i, s] = RELEASE
            elif is_closed:
                state[i, s] = TRANSPORT if moving else MANIPULATE
            else:  # open
                if moving:
                    state[i, s] = REACH
                elif still:
                    state[i, s] = IDLE
                else:
                    state[i, s] = MANIPULATE
        state[:, s] = _mode_filter(state[:, s], win=max(3, win // 2))

    any_present = track.present.any(axis=1).astype(np.float32)
    hand_speed = np.nanmax(np.where(track.present, speed, 0.0), axis=1)
    speed_n = np.clip(hand_speed / (4 * cfg.signal.move_speed_thresh), 0, 1)
    motion_n = np.clip(track.motion / 0.06, 0, 1)
    activity = _smooth(0.5 * any_present + 0.3 * speed_n + 0.2 * motion_n, win)
    activity = np.clip(activity, 0, 1)

    return Signals(
        times=track.times, fps=fps, present=track.present, wrist=wrist_i, speed=speed,
        pinch=pinch_s, openness=openness, scale=scale, closed=closed, state=state,
        activity=activity, luma=track.luma, motion=track.motion, hist=track.hist,
    )

def _mode_filter(x: np.ndarray, win: int) -> np.ndarray:
    if win < 3:
        return x
    half = win // 2
    out = x.copy()
    n = len(x)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        vals, counts = np.unique(x[a:b], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out
