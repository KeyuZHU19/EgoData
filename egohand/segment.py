from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .signals import (
    Signals, STATE_NAMES, ABSENT, IDLE, REACH, GRASP, TRANSPORT, MANIPULATE, RELEASE,
)

@dataclass
class Segment:
    level: str                 # "scene" | "activity" | "primitive"
    index: int                 # index within its level
    start_f: int               # inclusive (sample frames)
    end_f: int                 # exclusive
    start_s: float
    end_s: float
    label: str
    valid: bool = True
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)

    @property
    def dur_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

@dataclass
class SegmentTree:
    scenes: List[Segment]
    activities: List[Segment]
    primitives: List[Segment]

    def valid_activities(self) -> List[Segment]:
        return [a for a in self.activities if a.valid]

    def to_dict(self) -> dict:
        return {
            "scenes": [s.to_dict() for s in self.scenes],
            "activities": [s.to_dict() for s in self.activities],
            "primitives": [s.to_dict() for s in self.primitives],
        }

def _scene_boundaries(sig: Signals, cfg: Config) -> List[int]:
    import cv2
    n = sig.n
    fps = sig.fps
    lag = max(1, int(round(1.0 * fps)))
    hist = sig.hist
    drift = np.zeros(n, dtype=np.float32)
    for i in range(lag, n):
        c = cv2.compareHist(hist[i], hist[i - lag], cv2.HISTCMP_CORREL)
        drift[i] = 1.0 - float(c)
    thr = 1.0 - cfg.segment.scene_hist_corr_thresh
    raw = []
    for i in range(lag, n - 1):
        if drift[i] <= thr:
            continue
        lo, hi = max(lag, i - lag), min(n, i + lag + 1)
        if drift[i] >= drift[lo:hi].max() - 1e-6:
            raw.append(i)

    min_len = int(round(cfg.segment.scene_min_len_s * fps))
    bounds = [0]
    for i in raw:
        if i - bounds[-1] >= min_len:
            bounds.append(i)
    if n - bounds[-1] < min_len and len(bounds) > 1:
        bounds.pop()
    bounds.append(n)
    return sorted(set(bounds))

def _engaged_mask(sig: Signals, cfg: Config) -> np.ndarray:
    """Frames where a hand is present and the scene is bright enough."""
    present = sig.present.any(axis=1)
    bright = sig.luma > cfg.signal.dark_luma_thresh
    active = sig.activity > 0.25
    return present & bright & active

def _runs(mask: np.ndarray) -> List[tuple]:
    runs = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs

def _activity_segments(sig: Signals, cfg: Config, scene_bounds: List[int]) -> List[tuple]:
    fps = sig.fps
    mask = _engaged_mask(sig, cfg)
    merge_gap = int(round(cfg.segment.activity_merge_gap_s * fps))
    min_len = int(round(cfg.segment.activity_min_len_s * fps))

    segs = []
    for si in range(len(scene_bounds) - 1):
        a, b = scene_bounds[si], scene_bounds[si + 1]
        local = mask[a:b].copy()
        runs = _runs(local)
        merged = []
        for r in runs:
            if merged and r[0] - merged[-1][1] <= merge_gap:
                merged[-1] = (merged[-1][0], r[1])
            else:
                merged.append(list(r))
        for r in merged:
            s, e = a + r[0], a + r[1]
            if e - s >= min_len:
                segs.append((s, e, si))
    return segs

def _primitive_segments(sig: Signals, cfg: Config, a: int, b: int, slot: int) -> List[tuple]:
    fps = sig.fps
    min_len = max(1, int(round(cfg.segment.primitive_min_len_s * fps)))
    st = sig.state[a:b, slot]
    runs = []
    i = 0
    n = len(st)
    while i < n:
        j = i
        while j < n and st[j] == st[i]:
            j += 1
        runs.append([a + i, a + j, int(st[i])])
        i = j
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k in range(len(runs)):
            if runs[k][1] - runs[k][0] < min_len:
                if k == 0:
                    runs[1][0] = runs[0][0]
                elif k == len(runs) - 1:
                    runs[-2][1] = runs[-1][1]
                else:
                    left = runs[k - 1][1] - runs[k - 1][0]
                    right = runs[k + 1][1] - runs[k + 1][0]
                    if left >= right:
                        runs[k - 1][1] = runs[k][1]
                    else:
                        runs[k + 1][0] = runs[k][0]
                runs.pop(k)
                changed = True
                break
    return [(r[0], r[1], r[2]) for r in runs]

def _activity_stats(sig: Signals, a: int, b: int) -> dict:
    span = slice(a, b)
    present = sig.present[span]
    hand_frac = float(present.any(axis=1).mean())
    eng = (sig.state[span] == GRASP) | (sig.state[span] == TRANSPORT) | (sig.state[span] == MANIPULATE)
    dom = int(np.argmax(eng.sum(axis=0))) if eng.sum() else int(np.argmax(present.sum(axis=0)))
    st = sig.state[span, dom]
    n_grasp = int(np.sum(st == GRASP))
    n_release = int(np.sum(st == RELEASE))
    w = sig.wrist[span, dom]
    travel = float(np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1))) if len(w) > 1 else 0.0
    net = float(np.linalg.norm(w[-1] - w[0])) if len(w) > 1 else 0.0
    from collections import Counter
    state_hist = {STATE_NAMES[k]: int(v) for k, v in Counter(st.tolist()).items()}
    return {
        "hand_frac": round(hand_frac, 3),
        "dominant_hand": dom,
        "n_grasp": n_grasp,
        "n_release": n_release,
        "n_hands_max": int(present.sum(axis=1).max()) if len(present) else 0,
        "bimanual": bool(present.all(axis=1).mean() > 0.4),
        "wrist_travel": round(travel, 3),
        "wrist_net_disp": round(net, 3),
        "mean_activity": round(float(sig.activity[span].mean()), 3),
        "mean_luma": round(float(sig.luma[span].mean()), 1),
        "state_hist": state_hist,
    }

def _is_valid(stats: dict, dur_s: float, cfg: Config) -> bool:
    return (
        dur_s >= cfg.segment.valid_min_len_s
        and stats["hand_frac"] >= cfg.segment.valid_min_hand_frac
        and stats["mean_luma"] > cfg.signal.dark_luma_thresh
    )

def segment(sig: Signals, cfg: Config, scene_bounds=None) -> SegmentTree:
    fps = sig.fps
    t = sig.times

    def t_of(f):
        return float(t[min(f, len(t) - 1)])

    sbounds = scene_bounds if scene_bounds else _scene_boundaries(sig, cfg)
    scenes: List[Segment] = []
    for i in range(len(sbounds) - 1):
        a, b = sbounds[i], sbounds[i + 1]
        scenes.append(Segment("scene", i, a, b, t_of(a), t_of(b - 1), f"scene_{i}"))

    acts_raw = _activity_segments(sig, cfg, sbounds)
    activities: List[Segment] = []
    primitives: List[Segment] = []
    for ai, (a, b, scene_idx) in enumerate(acts_raw):
        stats = _activity_stats(sig, a, b)
        seg = Segment("activity", ai, a, b, t_of(a), t_of(b - 1),
                      label=f"activity_{ai}", parent=scene_idx, stats=stats)
        seg.valid = _is_valid(stats, seg.dur_s, cfg)
        scenes[scene_idx].children.append(ai)
        dom = stats["dominant_hand"]
        for (ps, pe, pstate) in _primitive_segments(sig, cfg, a, b, dom):
            pi = len(primitives)
            prim = Segment("primitive", pi, ps, pe, t_of(ps), t_of(pe - 1),
                           label=STATE_NAMES[pstate], parent=ai)
            prim.valid = seg.valid
            seg.children.append(pi)
            primitives.append(prim)
        activities.append(seg)

    for sc in scenes:
        sc.valid = any(activities[c].valid for c in sc.children) if sc.children else False
        if sc.children:
            sc.stats = {
                "n_activities": len(sc.children),
                "n_valid_activities": int(sum(activities[c].valid for c in sc.children)),
            }

    return SegmentTree(scenes=scenes, activities=activities, primitives=primitives)
