#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from egohand.config import Config                       # noqa: E402
from egohand.signals import Signals                     # noqa: E402
from egohand import segment as SEG                       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
VIDEOS = ["short1", "short2", "long1", "long2", "long3"]

def _signals_from_npz(npz, stride=1) -> Signals:
    d = {k: npz[k][::stride] for k in npz.files}
    n = len(d["times"])
    fps = 1.0 / np.median(np.diff(d["times"])) if n > 2 else 20.0
    return Signals(
        times=d["times"], fps=float(fps), present=d["present"], wrist=d["wrist"],
        speed=d["speed"], pinch=d["pinch"], closed=d["closed"], state=d["state"],
        activity=d["activity"], luma=d["luma"], motion=d["motion"],
        openness=np.zeros_like(d["speed"]), scale=np.zeros_like(d["speed"]),
        hist=np.zeros((n, 1), np.float32),
    )

def _valid_spans(sig: Signals, cfg: Config):
    """Valid-activity time spans using only the fps-independent activity layer."""
    segs = SEG._activity_segments(sig, cfg, [0, sig.n])
    spans = []
    for a, b, _ in segs:
        stats = SEG._activity_stats(sig, a, b)
        dur = float(sig.times[min(b, sig.n - 1)] - sig.times[a])
        if SEG._is_valid(stats, dur, cfg):
            spans.append((float(sig.times[a]), float(sig.times[min(b, sig.n - 1)])))
    return spans

def _coverage(spans, T, dt=0.1):
    grid = np.zeros(int(T / dt) + 1, bool)
    for s, e in spans:
        grid[int(s / dt):int(e / dt) + 1] = True
    return grid

def _iou(a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 1.0

def evaluate():
    cfg = Config()
    rows = []
    for v in VIDEOS:
        vdir = os.path.join(OUT, v)
        ann_p = os.path.join(vdir, "annotation.json")
        npz_p = os.path.join(vdir, "signals.npz")
        if not (os.path.exists(ann_p) and os.path.exists(npz_p)):
            continue
        ann = json.load(open(ann_p, encoding="utf-8"))
        npz = np.load(npz_p)

        sig_full = _signals_from_npz(npz, 1)
        sig_half = _signals_from_npz(npz, 2)
        T = float(sig_full.times[-1])
        spans_full = _valid_spans(sig_full, cfg)
        spans_half = _valid_spans(sig_half, cfg)
        stability = _iou(_coverage(spans_full, T), _coverage(spans_half, T))

        coverage = float(npz["present"].any(axis=1).mean())

        acts = ann["segmentation"]["activities"]
        valid = [a for a in acts if a["valid"]]
        grounded = sum(1 for a in valid if a.get("semantic", {}).get("task"))
        with_obj = sum(1 for a in valid if a.get("semantic", {}).get("objects"))
        grounded_frac = grounded / max(1, len(valid))
        obj_frac = with_obj / max(1, len(valid))

        rt = ann.get("retarget", {})
        rt_err = rt.get("mean_track_err_mm")
        rt_shape = rt.get("shape_similarity")   # image-plane human-vs-robot fidelity
        ego = ann.get("egomotion", {})

        rows.append({
            "video": v,
            "duration_s": ann["video"]["duration_s"],
            "valid_activities": len(valid),
            "hand_coverage": round(coverage, 3),
            "seg_stability_iou@halffps": round(stability, 3),
            "caption_grounded_frac": round(grounded_frac, 3),
            "caption_object_frac": round(obj_frac, 3),
            "retarget_err_mm": rt_err,
            "retarget_shape_similarity": rt_shape,
            "ego_stabilized": f"{ego.get('n_stabilized','-')}/{ego.get('n_activities','-')}",
            "ego_jitter_reduction": ego.get("mean_jitter_reduction_when_applied"),
        })

    agg = {}
    if rows:
        agg = {
            "mean_seg_stability_iou": round(float(np.mean([r["seg_stability_iou@halffps"] for r in rows])), 3),
            "mean_hand_coverage": round(float(np.mean([r["hand_coverage"] for r in rows])), 3),
            "mean_caption_grounded_frac": round(float(np.mean([r["caption_grounded_frac"] for r in rows])), 3),
            "mean_retarget_err_mm": round(float(np.mean([r["retarget_err_mm"] for r in rows if r["retarget_err_mm"]])), 2)
            if any(r["retarget_err_mm"] for r in rows) else None,
            "mean_retarget_shape_similarity": round(float(np.mean(
                [r["retarget_shape_similarity"] for r in rows if r["retarget_shape_similarity"]])), 3)
            if any(r["retarget_shape_similarity"] for r in rows) else None,
        }
    out = {"per_video": rows, "aggregate": agg}
    os.makedirs(os.path.join(ROOT, "report"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "report", "eval_metrics.json"), "w"),
              ensure_ascii=False, indent=2)

    print(f"{'video':7} {'dur':>4} {'valid':>5} {'cover':>6} {'stab':>5} "
          f"{'grnd':>5} {'rt_mm':>6} {'ego':>7}")
    for r in rows:
        print(f"{r['video']:7} {r['duration_s']:>4.0f} {r['valid_activities']:>5} "
              f"{r['hand_coverage']:>6.2f} {r['seg_stability_iou@halffps']:>5.2f} "
              f"{r['caption_grounded_frac']:>5.2f} "
              f"{(r['retarget_err_mm'] or 0):>6.1f} {r['ego_stabilized']:>7}")
    print("aggregate:", json.dumps(agg, ensure_ascii=False))
    return out

if __name__ == "__main__":
    evaluate()
