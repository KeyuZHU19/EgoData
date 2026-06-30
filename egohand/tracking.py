from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

WRIST = 0

@dataclass
class _Slot:
    alive: bool = False
    pos: Optional[np.ndarray] = None      # wrist (x,y) normalized
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, np.float32))
    lm: Optional[np.ndarray] = None       # (21,3)
    world: Optional[np.ndarray] = None
    label: int = 0
    score: float = 0.0
    coast: int = 0
    pred: Optional[np.ndarray] = None

@dataclass
class SlotOut:
    present: bool
    coasted: bool
    lm: Optional[np.ndarray]
    world: Optional[np.ndarray]
    label: int
    score: float

class SlotTracker:
    def __init__(self, n_slots: int = 2, gate: float = 0.18, max_coast: int = 15,
                 use_flow: bool = True, vel_decay: float = 0.85):
        self.slots = [_Slot() for _ in range(n_slots)]
        self.gate = gate
        self.max_coast = max_coast
        self.use_flow = use_flow
        self.vel_decay = vel_decay

    def step(self, dets: List[dict], gray=None, prev_gray=None) -> List[SlotOut]:
        for sl in self.slots:
            sl.pred = (sl.pos + sl.vel) if (sl.alive and sl.pos is not None) else None

        pairs = []
        for di, d in enumerate(dets):
            for si, sl in enumerate(self.slots):
                if sl.pred is None:
                    continue
                pairs.append((float(np.linalg.norm(d["wrist"] - sl.pred)), di, si))
        pairs.sort(key=lambda p: p[0])
        det2slot, used_det, used_slot = {}, set(), set()
        for c, di, si in pairs:
            if di in used_det or si in used_slot or c > self.gate:
                continue
            det2slot[di] = si
            used_det.add(di)
            used_slot.add(si)

        for si, sl in enumerate(self.slots):
            di = next((d for d, s in det2slot.items() if s == si), None)
            if di is not None:
                d = dets[di]
                if sl.alive and sl.pos is not None:
                    sl.vel = 0.6 * sl.vel + 0.4 * (d["wrist"] - sl.pos)
                else:
                    sl.vel = np.zeros(2, np.float32)
                sl.pos, sl.lm, sl.world = d["wrist"].astype(np.float32), d["lm"], d["world"]
                sl.label, sl.score, sl.coast, sl.alive = d["label"], d["score"], 0, True
            elif sl.alive and sl.coast < self.max_coast and sl.pos is not None:
                newpos = sl.pred.copy()
                if self.use_flow and gray is not None and prev_gray is not None:
                    fp = _lk_point(prev_gray, gray, sl.pos)
                    if fp is not None and np.linalg.norm(fp - sl.pred) < self.gate:
                        newpos = 0.5 * fp + 0.5 * sl.pred
                delta = (newpos - sl.pos).astype(np.float32)
                sl.pos = newpos.astype(np.float32)
                sl.vel = sl.vel * self.vel_decay
                if sl.lm is not None:
                    lm = sl.lm.copy()
                    lm[:, 0] += delta[0]
                    lm[:, 1] += delta[1]
                    sl.lm = lm
                sl.coast += 1
            else:
                sl.alive = False

        for di, d in enumerate(dets):
            if di in used_det:
                continue
            for si, sl in enumerate(self.slots):
                if not sl.alive and si not in used_slot:
                    sl.pos, sl.vel = d["wrist"].astype(np.float32), np.zeros(2, np.float32)
                    sl.lm, sl.world = d["lm"], d["world"]
                    sl.label, sl.score, sl.coast, sl.alive = d["label"], d["score"], 0, True
                    used_slot.add(si)
                    used_det.add(di)
                    break

        out = []
        for si, sl in enumerate(self.slots):
            coasted = sl.alive and sl.coast > 0
            out.append(SlotOut(sl.alive, coasted, sl.lm, sl.world, sl.label, sl.score)
                       if sl.alive else SlotOut(False, False, None, None, 0, 0.0))
        return out

def _lk_point(prev_gray, gray, pos_norm):
    import cv2
    h, w = gray.shape[:2]
    p0 = np.array([[[pos_norm[0] * w, pos_norm[1] * h]]], np.float32)
    p1, st, err = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, p0, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    if st is None or int(st[0, 0]) != 1:
        return None
    x, y = p1[0, 0]
    if not (0 <= x < w and 0 <= y < h):
        return None
    return np.array([x / w, y / h], np.float32)
