from __future__ import annotations

import numpy as np

from .config import Config
from .hands import HandTrack, WRIST
from .io_utils import iter_frames

def _to3x3(M):
    T = np.eye(3, dtype=np.float64)
    T[:2, :] = M
    return T

def estimate_camera_affine(video_path: str, track: HandTrack, cfg: Config,
                           work_w: int = 640) -> np.ndarray:
    import cv2
    N = track.n
    W, H = track.meta.width, track.meta.height
    sc = work_w / float(W)
    cam = np.tile(np.eye(2, 3, dtype=np.float32), (N, 1, 1))
    orb = cv2.ORB_create(nfeatures=600)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev_kp = prev_des = None

    def hand_mask(f, h, w):
        m = np.full((h, w), 255, np.uint8)
        for s in range(2):
            if track.present[f, s]:
                xs = track.lm[f, s, :, 0] * w
                ys = track.lm[f, s, :, 1] * h
                x0, x1 = int(xs.min()), int(xs.max())
                y0, y1 = int(ys.min()), int(ys.max())
                pad_x = int(0.5 * (x1 - x0) + 12)
                pad_y = int(0.5 * (y1 - y0) + 12)
                cv2.rectangle(m, (x0 - pad_x, y0 - pad_y), (x1 + pad_x, y1 + pad_y), 0, -1)
        return m

    for f, _, frame in iter_frames(video_path, sample_fps=cfg.sample_fps, max_frames=cfg.max_frames):
        if f >= N:
            break
        small = cv2.resize(frame, (int(W * sc), int(H * sc)))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        kp, des = orb.detectAndCompute(gray, hand_mask(f, h, w))
        if prev_des is not None and des is not None and len(des) >= 8 and len(prev_des) >= 8:
            matches = bf.match(prev_des, des)
            if len(matches) >= 8:
                matches = sorted(matches, key=lambda m: m.distance)[:200]
                p0 = np.float32([prev_kp[m.queryIdx].pt for m in matches])
                p1 = np.float32([kp[m.trainIdx].pt for m in matches])
                M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                                     ransacReprojThreshold=3.0)
                if M is not None:
                    cam[f] = _affine_norm(M, w, h)
        prev_kp, prev_des = kp, des
    return cam

def _affine_norm(M, w, h):
    """Convert a pixel-space affine (work res) to normalized-[0,1] image coords."""
    S = np.array([[w, 0], [0, h]], dtype=np.float64)
    Sinv = np.array([[1.0 / w, 0], [0, 1.0 / h]], dtype=np.float64)
    A = M[:, :2].astype(np.float64)
    t = M[:, 2].astype(np.float64)
    An = Sinv @ A @ S
    tn = Sinv @ t
    out = np.zeros((2, 3), np.float32)
    out[:, :2] = An
    out[:, 2] = tn
    return out

def smooth_affine(cam: np.ndarray, win: int = 5) -> np.ndarray:
    N = len(cam)
    if win < 3 or N < win:
        return cam
    ang = np.zeros(N); sca = np.ones(N); tx = np.zeros(N); ty = np.zeros(N)
    for i in range(N):
        A = cam[i][:, :2]
        s = float(np.sqrt(max(np.linalg.det(A), 1e-9)))
        sca[i] = s
        ang[i] = float(np.arctan2(A[1, 0], A[0, 0]))
        tx[i], ty[i] = cam[i][0, 2], cam[i][1, 2]
    k = np.ones(win) / win
    def sm(x):
        return np.convolve(x, k, mode="same")
    ang, sca, tx, ty = sm(ang), sm(sca), sm(tx), sm(ty)
    out = np.tile(np.eye(2, 3, dtype=np.float32), (N, 1, 1))
    for i in range(N):
        c, s = np.cos(ang[i]) * sca[i], np.sin(ang[i]) * sca[i]
        out[i] = np.array([[c, -s, tx[i]], [s, c, ty[i]]], np.float32)
    return out

def stabilize_uv(uv: np.ndarray, present: np.ndarray, cam: np.ndarray,
                 ref: int, start: int, end: int) -> np.ndarray:
    out = uv.copy()
    T = np.eye(3)
    Ts = {ref: np.eye(3)}
    acc = np.eye(3)
    for i in range(ref + 1, end):
        acc = acc @ np.linalg.inv(_to3x3(cam[i]))
        Ts[i] = acc.copy()
    acc = np.eye(3)
    for i in range(ref - 1, start - 1, -1):
        acc = acc @ _to3x3(cam[i + 1])
        Ts[i] = acc.copy()
    for i in range(start, end):
        Ti = Ts.get(i)
        if Ti is None:
            continue
        p = np.array([uv[i, 0], uv[i, 1], 1.0])
        q = Ti @ p
        out[i] = q[:2]
    return out

def analyze(track: HandTrack, sig, tree, cam: np.ndarray, cfg: Config,
            cam_move_thresh: float = 0.004) -> dict:
    cam = smooth_affine(cam, win=5)
    per = []
    best = None
    for a in tree.valid_activities():
        ds = a.stats["dominant_hand"]
        uv = sig.wrist[:, ds, :]
        pres = track.present[:, ds]
        seg = slice(a.start_f, a.end_f)
        idx = np.where(pres[seg])[0]
        if len(idx) < 5:
            continue
        ref = a.start_f + int(idx[0])
        stab = stabilize_uv(uv, pres, cam, ref, a.start_f, a.end_f)
        jr = jitter(uv[seg], pres[seg])
        js = jitter(stab[seg], pres[seg])
        cm = float(np.mean([np.linalg.norm(cam[i][:, 2])
                            for i in range(a.start_f + 1, a.end_f)]))
        applied = bool(js < jr and cm > cam_move_thresh)
        red = (jr - js) / max(jr, 1e-9)
        per.append({"activity": a.index, "camera_motion": round(cm, 4),
                    "jitter_raw": round(jr, 5), "jitter_stab": round(js, 5),
                    "stabilized": applied, "jitter_reduction": round(red, 3)})
        if applied and (best is None or red > best["red"]):
            best = {"red": red, "activity": a.index, "seg": (a.start_f, a.end_f),
                    "raw": uv[seg][idx].copy(), "stab": stab[seg][idx].copy()}
    applied_n = sum(p["stabilized"] for p in per)
    reds = [p["jitter_reduction"] for p in per if p["stabilized"]]
    summary = {
        "n_activities": len(per),
        "n_stabilized": int(applied_n),
        "mean_camera_motion_per_frame": round(float(np.mean([p["camera_motion"] for p in per])), 4) if per else 0.0,
        "mean_jitter_reduction_when_applied": round(float(np.mean(reds)), 3) if reds else 0.0,
        "note": "Camera ego-motion removed per-activity via ORB affine; applied only "
                "where it reduces jitter and the head actually moved (adaptive guard).",
        "per_activity": per,
    }
    return {"summary": summary, "best": best}

def jitter(uv: np.ndarray, present: np.ndarray) -> float:
    """High-frequency energy of a path (proxy for jitter/drift). Lower is smoother."""
    idx = np.where(present)[0]
    if len(idx) < 3:
        return 0.0
    p = uv[idx]
    acc = np.diff(p, n=2, axis=0)
    return float(np.mean(np.linalg.norm(acc, axis=1)))
