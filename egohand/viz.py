from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from .config import Config
from .hands import HandTrack
from .signals import Signals, STATE_NAMES
from .segment import SegmentTree
from .geometry import HandTrajectory
from .io_utils import iter_frames, VideoWriter

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm base
]

STATE_COLOR = {
    "absent": (120, 120, 120), "idle": (180, 180, 90), "reach": (60, 200, 255),
    "grasp": (0, 0, 255), "transport": (0, 200, 0), "manipulate": (255, 120, 0),
    "release": (200, 0, 200),
}
SLOT_COLOR = [(0, 220, 255), (255, 140, 0)]   # slot0, slot1 (BGR)

def _draw_hand(img, lm21, color, W, H, trail=None):
    pts = [(int(lm21[i, 0] * W), int(lm21[i, 1] * H)) for i in range(21)]
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 5 if i in (4, 8, 0) else 3
        cv2.circle(img, p, r, color, -1, cv2.LINE_AA)
    if trail is not None and len(trail) > 1:
        n = len(trail)
        for k in range(1, n):
            frac = k / n  # older segments fade toward black
            c = tuple(int(cc * (0.25 + 0.75 * frac)) for cc in color)
            cv2.line(img, trail[k - 1], trail[k], c, 2, cv2.LINE_AA)

def _active_segment(tree: SegmentTree, level_segs, f) -> Optional[object]:
    for seg in level_segs:
        if seg.start_f <= f < seg.end_f:
            return seg
    return None

def _build_draw_track(track: HandTrack, cfg: Config):
    from .hands import WRIST
    N, fps = track.n, track.sample_fps
    lm = track.lm.copy()
    conf = track.present & (track.score >= cfg.overlay_min_score)
    draw_present = conf.copy()
    max_gap = max(1, int(round(cfg.overlay_gap_fill_s * fps)))
    win = max(3, int(round(cfg.overlay_smooth_s * fps)))
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win) / win
    for s in range(2):
        idx = np.where(conf[:, s])[0]
        if len(idx) == 0:
            draw_present[:, s] = False
            continue
        dp = conf[:, s].copy()
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < (b - a) <= max_gap:
                jump = float(np.linalg.norm(lm[b, s, WRIST, :2] - lm[a, s, WRIST, :2]))
                if jump <= cfg.overlay_gap_jump:      # only bridge near-static dropouts
                    w = (np.arange(a + 1, b) - a) / (b - a)
                    lm[a + 1:b, s] = (1 - w)[:, None, None] * lm[a, s] + w[:, None, None] * lm[b, s]
                    dp[a + 1:b] = True
        draw_present[:, s] = dp
        for r0, r1 in _runs_bool(dp):
            if r1 - r0 >= win:
                seg = lm[r0:r1, s].reshape(r1 - r0, -1)
                sm = np.stack([np.convolve(seg[:, c], kernel, mode="same")
                               for c in range(seg.shape[1])], axis=1)
                sm[0], sm[-1] = seg[0], seg[-1]
                lm[r0:r1, s] = sm.reshape(r1 - r0, 21, 3)
    return lm, draw_present

def _runs_bool(mask):
    runs, n, i = [], len(mask), 0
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

def render_overlay(video_path: str, track: HandTrack, sig: Signals, tree: SegmentTree,
                   cfg: Config, out_path: str, max_seconds: float = 0.0):
    W, H = track.meta.width, track.meta.height
    s_fps = sig.fps
    scale = min(1.0, cfg.overlay_max_width / max(1, W))
    OW, OH = int(round(W * scale)), int(round(H * scale))
    fs = OW / 1600.0

    lm_s, draw_present = _build_draw_track(track, cfg)
    trail_len = int(round(0.4 * s_fps))

    writer = VideoWriter(out_path, fps=s_fps)
    it = iter_frames(video_path, sample_fps=cfg.sample_fps, max_frames=cfg.max_frames)
    for f, t, frame in it:
        if f >= track.n:
            break
        if max_seconds and t > max_seconds:
            break
        img = cv2.resize(frame, (OW, OH)) if scale < 1.0 else frame
        coasted = getattr(track, "coasted", None)
        for s in range(2):
            if draw_present[f, s]:
                trail = _trail(lm_s, draw_present, f, s, trail_len, OW, OH)
                is_coast = bool(coasted[f, s]) if coasted is not None else False
                col = tuple(int(c * 0.5) for c in SLOT_COLOR[s]) if is_coast else SLOT_COLOR[s]
                _draw_hand(img, lm_s[f, s], col, OW, OH, trail)
                if is_coast:
                    wr = (int(lm_s[f, s, 0, 0] * OW), int(lm_s[f, s, 0, 1] * OH))
                    cv2.putText(img, "occluded (tracked)", (wr[0] - 40, wr[1] + 22),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * fs, col, 1)

        sc = _active_segment(tree, tree.scenes, f)
        ac = _active_segment(tree, tree.activities, f)
        pr = _active_segment(tree, tree.primitives, f)
        cv2.rectangle(img, (0, 0), (OW, int(0.11 * OH)), (0, 0, 0), -1)
        cv2.putText(img, f"t={t:6.2f}s | scene {sc.index if sc else '-'} | "
                         f"activity {ac.index if ac else '-'} "
                         f"[{'VALID' if (ac and ac.valid) else 'gap'}]",
                    (12, int(0.04 * OH)), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * fs, (255, 255, 255), 2)
        if pr:
            col = STATE_COLOR.get(pr.label, (255, 255, 255))
            cv2.putText(img, f"primitive: {pr.label.upper()}", (12, int(0.085 * OH)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95 * fs, col, 2)
        for s in range(2):
            if draw_present[f, s]:
                stn = STATE_NAMES[int(sig.state[f, s])]
                col = STATE_COLOR.get(stn, (255, 255, 255))
                cv2.putText(img, f"{track.slot_label(s)}: {stn} "
                                 f"{'(contact)' if sig.closed[f, s] else ''}",
                            (12, OH - 16 - int(30 * fs) * s),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75 * fs, col, 2)
        writer.write(img)
    writer.close()
    return out_path

def _trail(lm_s, draw_present, f, s, trail_len, W, H):
    a = max(0, f - trail_len)
    return [(int(lm_s[k, s, 0, 0] * W), int(lm_s[k, s, 0, 1] * H))
            for k in range(a, f + 1) if draw_present[k, s]]

def plot_timeline(sig: Signals, tree: SegmentTree, out_path: str, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    t = sig.times
    T = float(t[-1]) if len(t) else 1.0
    fig, axes = plt.subplots(5, 1, figsize=(14, 9), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1, 1.4, 1, 1]})

    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for sc in tree.scenes:
        ax.add_patch(Rectangle((sc.start_s, 0), sc.dur_s, 1,
                     color=cmap(sc.index % 10), alpha=0.6))
        ax.text((sc.start_s + sc.end_s) / 2, 0.5, f"S{sc.index}",
                ha="center", va="center", fontsize=9)
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_ylabel("scene")

    ax = axes[1]
    for a in tree.activities:
        c = (0.2, 0.7, 0.2) if a.valid else (0.7, 0.7, 0.7)
        ax.add_patch(Rectangle((a.start_s, 0), a.dur_s, 1, color=c, alpha=0.8))
        ax.text((a.start_s + a.end_s) / 2, 0.5, f"A{a.index}",
                ha="center", va="center", fontsize=8)
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_ylabel("activity")

    ax = axes[2]
    for p in tree.primitives:
        col = np.array(STATE_COLOR.get(p.label, (200, 200, 200)))[::-1] / 255.0
        ax.add_patch(Rectangle((p.start_s, 0), p.dur_s, 1, color=col, alpha=0.85))
    ax.set_ylim(0, 1); ax.set_yticks([]); ax.set_ylabel("primitive")
    handles = [plt.Rectangle((0, 0), 1, 1, color=np.array(c)[::-1] / 255.0)
               for c in STATE_COLOR.values()]
    ax.legend(handles, list(STATE_COLOR.keys()), ncol=7, fontsize=7,
              loc="upper center", bbox_to_anchor=(0.5, 1.55))

    ax = axes[3]
    ax.plot(t, sig.present[:, 0].astype(float), label="hand0", color="tab:orange", lw=1)
    ax.plot(t, sig.present[:, 1].astype(float) * 0.95, label="hand1", color="tab:blue", lw=1)
    ax.plot(t, sig.activity, label="activity", color="black", lw=1, alpha=0.6)
    ax.set_ylabel("presence /\nactivity"); ax.set_ylim(-0.05, 1.1)
    ax.legend(ncol=3, fontsize=7, loc="upper right")

    ax = axes[4]
    ds = sig.dominant_slot()
    ax.plot(t, sig.speed[:, ds], label=f"wrist speed (hand{ds})", color="tab:red", lw=1)
    ax2 = ax.twinx()
    ax2.plot(t, sig.pinch[:, ds], label="grasp aperture", color="tab:green", lw=1, alpha=0.7)
    ax.set_ylabel("speed"); ax2.set_ylabel("aperture")
    ax.set_xlabel("time (s)"); ax.set_xlim(0, T)
    ax.legend(fontsize=7, loc="upper left"); ax2.legend(fontsize=7, loc="upper right")

    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path

def plot_egomotion(best: dict, out_path: str, title: str = ""):
    """Raw vs camera-motion-compensated wrist path for the most-improved activity."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    raw, stab = best["raw"], best["stab"]
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.plot(raw[:, 0], raw[:, 1], "-o", ms=2, label="raw (camera + hand motion)", alpha=0.8)
    ax.plot(stab[:, 0], stab[:, 1], "-o", ms=2, label="stabilized (hand motion)", alpha=0.8)
    ax.set_title(f"Ego-motion compensation — activity {best['activity']}\n"
                 f"jitter -{100*best['red']:.0f}%")
    ax.invert_yaxis(); ax.set_aspect("equal"); ax.set_xlabel("u"); ax.set_ylabel("v")
    ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path

def plot_trajectory_3d(trajs: List[HandTrajectory], out_path: str, title: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for tr in trajs:
        m = tr.present
        ax1.plot(tr.uv[m, 0], tr.uv[m, 1], label=f"{tr.label} wrist", lw=1.5)
        xyz = tr.xyz_cam[m]
        ax2.plot(xyz[:, 0], xyz[:, 2], -xyz[:, 1], label=tr.label, lw=1.5)
    ax1.set_title("2D wrist path (image)"); ax1.invert_yaxis()
    ax1.set_xlabel("u"); ax1.set_ylabel("v"); ax1.legend(fontsize=8); ax1.set_aspect("equal")
    ax2.set_title("3D wrist path (camera frame, m)")
    ax2.set_xlabel("X"); ax2.set_ylabel("Z"); ax2.set_zlabel("-Y"); ax2.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    import os
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
