from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .config import Config
from .hands import HandTrack, WRIST, MIDDLE_MCP, INDEX_TIP, THUMB_TIP
from .signals import Signals

HAND_REF_LEN_M = 0.095
INDEX_MCP, PINKY_MCP = 5, 17

@dataclass
class HandTrajectory:
    slot: int
    label: str
    times: np.ndarray          # (N,)
    present: np.ndarray        # (N,) bool
    uv: np.ndarray             # (N,2) normalized image wrist (x,y)
    xyz_cam: np.ndarray        # (N,3) metric wrist in camera frame (meters)
    quat: np.ndarray           # (N,4) wrist orientation (w,x,y,z), camera frame
    pinch: np.ndarray          # (N,) grasp aperture ratio
    closed: np.ndarray         # (N,) bool in-contact
    state: np.ndarray          # (N,) primitive state id
    grasp_point_uv: np.ndarray  # (N,2) thumb-index midpoint (approx contact/object loc)

    def to_records(self) -> List[dict]:
        out = []
        for i in range(len(self.times)):
            out.append({
                "t": round(float(self.times[i]), 4),
                "hand": self.label,
                "present": bool(self.present[i]),
                "u": round(float(self.uv[i, 0]), 5),
                "v": round(float(self.uv[i, 1]), 5),
                "X": round(float(self.xyz_cam[i, 0]), 5),
                "Y": round(float(self.xyz_cam[i, 1]), 5),
                "Z": round(float(self.xyz_cam[i, 2]), 5),
                "qw": round(float(self.quat[i, 0]), 5),
                "qx": round(float(self.quat[i, 1]), 5),
                "qy": round(float(self.quat[i, 2]), 5),
                "qz": round(float(self.quat[i, 3]), 5),
                "pinch": round(float(self.pinch[i]), 4),
                "closed": bool(self.closed[i]),
                "state": int(self.state[i]),
            })
        return out

def _smooth_xyz(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 2 or len(x) < win:
        return x
    try:
        from scipy.signal import savgol_filter
        w = win if win % 2 == 1 else win + 1
        w = min(w, len(x) - (1 - len(x) % 2))
        if w >= 5:
            return savgol_filter(x, w, 2, axis=0)
    except Exception:
        pass
    k = np.ones(win) / win
    return np.stack([np.convolve(x[:, c], k, mode="same") for c in range(x.shape[1])], axis=1)

def _palm_quat(lm21: np.ndarray) -> np.ndarray:
    """Wrist orientation quaternion (w,x,y,z) from a palm frame on the landmarks."""
    from scipy.spatial.transform import Rotation
    wr = lm21[WRIST]
    ax = lm21[INDEX_MCP] - lm21[PINKY_MCP]      # across the palm
    fwd = lm21[MIDDLE_MCP] - wr                  # along the palm
    x = ax / (np.linalg.norm(ax) + 1e-9)
    z = np.cross(x, fwd)
    z = z / (np.linalg.norm(z) + 1e-9)           # palm normal
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    q = Rotation.from_matrix(R).as_quat()        # (x,y,z,w)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)

def extract(track: HandTrack, sig: Signals, cfg: Config,
            min_present_frac: float = 0.15) -> List[HandTrajectory]:
    n = track.n
    fps = sig.fps
    W, H = track.meta.width, track.meta.height
    f_px = cfg.geometry.focal_ratio * W
    cx, cy = W / 2.0, H / 2.0
    win = max(3, int(round(cfg.geometry.trajectory_smooth_s * fps)))

    trajs: List[HandTrajectory] = []
    for s in range(2):
        if track.present[:, s].mean() < min_present_frac:
            continue
        uv = sig.wrist[:, s, :].copy()           # already gap-interpolated
        scale = sig.scale[:, s].copy()
        valid = ~np.isnan(scale)
        if valid.sum() < 3:
            continue
        scale_i = np.interp(np.arange(n), np.where(valid)[0], scale[valid])
        scale_px = np.clip(scale_i * W, 1.0, None)
        Z = f_px * HAND_REF_LEN_M / scale_px      # depth (m)
        Z = np.clip(Z, 0.2, 1.2)
        u_px = uv[:, 0] * W
        v_px = uv[:, 1] * H
        X = (u_px - cx) / f_px * Z
        Y = (v_px - cy) / f_px * Z
        xyz = np.stack([X, Y, Z], axis=1).astype(np.float32)
        xyz = _smooth_xyz(xyz, win)
        uv = _smooth_xyz(uv, win)

        quat = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
        gp = np.full((n, 2), np.nan, dtype=np.float32)
        for i in range(n):
            if track.present[i, s]:
                lm = track.lm[i, s]
                try:
                    quat[i] = _palm_quat(lm)
                except Exception:
                    pass
                gp[i] = 0.5 * (lm[THUMB_TIP, :2] + lm[INDEX_TIP, :2])

        trajs.append(HandTrajectory(
            slot=s, label=track.slot_label(s), times=track.times,
            present=track.present[:, s].copy(), uv=uv.astype(np.float32),
            xyz_cam=xyz, quat=quat, pinch=sig.pinch[:, s].copy(),
            closed=sig.closed[:, s].copy(), state=sig.state[:, s].copy(),
            grasp_point_uv=gp,
        ))
    return trajs

def save_trajectory_csv(trajs: List[HandTrajectory], path: str):
    import csv
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    rows = []
    for tr in trajs:
        rows.extend(tr.to_records())
    rows.sort(key=lambda r: (r["t"], r["hand"]))
    fields = ["t", "hand", "present", "u", "v", "X", "Y", "Z",
              "qw", "qx", "qy", "qz", "pinch", "closed", "state"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
