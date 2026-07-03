#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import os
import sys

import cv2
import numpy as np
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--sample-fps", type=float, default=30.0)
    ap.add_argument("--mesh", action="store_true", help="also store MANO vertices")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import (
        WiLorHandPose3dEstimationPipeline,
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = WiLorHandPose3dEstimationPipeline(device=dev, dtype=torch.float16)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("cannot open", args.video, file=sys.stderr)
        sys.exit(1)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stride = max(1, int(round(src_fps / args.sample_fps))) if args.sample_fps > 0 else 1

    rec = {k: [] for k in ["present", "kp2d", "kp3d", "gorient", "hpose",
                           "betas", "cam_t", "is_right", "verts", "times"]}
    prev_pos = [None, None]
    focal = [0.0]
    raw = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if raw % stride == 0:
            t = raw / src_fps
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            try:
                out = pipe.predict(img)
            except Exception:
                out = []
            if out and focal[0] == 0.0:
                focal[0] = float(out[0]["wilor_preds"].get("scaled_focal_length", 0.0))
            slots = _assoc(out, prev_pos, W, H)
            _append(rec, slots, t, W, H, args.mesh)
            if args.max_frames and len(rec["times"]) >= args.max_frames:
                break
        raw += 1
    cap.release()

    name = os.path.splitext(os.path.basename(args.video))[0]
    odir = os.path.join(args.out, name)
    os.makedirs(odir, exist_ok=True)
    arrs = {k: np.asarray(v) for k, v in rec.items() if not (k == "verts" and not args.mesh)}
    arrs["meta"] = np.array([W, H, args.sample_fps, focal[0]], dtype=np.float32)
    np.savez_compressed(os.path.join(odir, "wilor.npz"), **arrs)
    n = len(rec["times"])
    print(f"[wilor] {name}: {n} frames @ {args.sample_fps}fps -> {odir}/wilor.npz "
          f"(hand0 {int(np.sum([p[0] for p in rec['present']]))}, "
          f"hand1 {int(np.sum([p[1] for p in rec['present']]))})")

def _assoc(out, prev_pos, W, H):
    """Assign WiLoR detections to 2 persistent slots by 2D wrist proximity."""
    dets = []
    for h in out:
        wp = h["wilor_preds"]
        kp2d = np.asarray(wp["pred_keypoints_2d"][0], dtype=np.float32)  # (21,2) px
        wrist = kp2d[0] / np.array([W, H])
        dets.append((wrist, h, kp2d))
    slots = [None, None]
    used = set()
    for wrist, h, kp2d in dets:
        best, bc = None, 1e9
        for s in range(2):
            if s in used or prev_pos[s] is None:
                continue
            c = float(np.linalg.norm(wrist - prev_pos[s]))
            if c < bc:
                bc, best = c, s
        if best is not None and bc < 0.25:
            slots[best] = (h, kp2d); used.add(best)
    for wrist, h, kp2d in dets:
        if any(sl is not None and sl[1] is kp2d for sl in slots):
            continue
        for s in range(2):
            if slots[s] is None and s not in used:
                slots[s] = (h, kp2d); used.add(s)
                break
    for s in range(2):
        prev_pos[s] = (slots[s][1][0] / np.array([W, H])) if slots[s] else None
    return slots

def _append(rec, slots, t, W, H, want_mesh):
    present = np.zeros(2, bool)
    kp2d = np.full((2, 21, 2), np.nan, np.float32)
    kp3d = np.full((2, 21, 3), np.nan, np.float32)
    gorient = np.zeros((2, 3), np.float32)
    hpose = np.zeros((2, 15, 3), np.float32)
    betas = np.zeros((2, 10), np.float32)
    cam_t = np.zeros((2, 3), np.float32)
    is_right = np.zeros(2, np.int8)
    verts = np.full((2, 778, 3), np.nan, np.float32) if want_mesh else None
    for s in range(2):
        if slots[s] is None:
            continue
        h, kp = slots[s]
        wp = h["wilor_preds"]
        present[s] = True
        kp2d[s] = kp / np.array([W, H])
        kp3d[s] = np.asarray(wp["pred_keypoints_3d"][0], np.float32)
        gorient[s] = np.asarray(wp["global_orient"][0, 0], np.float32)
        hpose[s] = np.asarray(wp["hand_pose"][0], np.float32)
        betas[s] = np.asarray(wp["betas"][0], np.float32)
        cam_t[s] = np.asarray(wp["pred_cam_t_full"][0], np.float32)
        is_right[s] = int(h["is_right"])
        if want_mesh:
            verts[s] = np.asarray(wp["pred_vertices"][0], np.float32)
    rec["present"].append(present); rec["kp2d"].append(kp2d); rec["kp3d"].append(kp3d)
    rec["gorient"].append(gorient); rec["hpose"].append(hpose); rec["betas"].append(betas)
    rec["cam_t"].append(cam_t); rec["is_right"].append(is_right); rec["times"].append(t)
    if want_mesh:
        rec["verts"].append(verts)

if __name__ == "__main__":
    main()
