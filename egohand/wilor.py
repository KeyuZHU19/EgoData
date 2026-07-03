from __future__ import annotations

import os
from typing import Optional

import numpy as np

WRIST = 0
FACES_PATH = "models/mano_faces.npy"

def load(odir: str) -> Optional[dict]:
    p = os.path.join(odir, "wilor.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    return {k: d[k] for k in d.files}

def _faces() -> Optional[np.ndarray]:
    return np.load(FACES_PATH).astype(np.int32) if os.path.exists(FACES_PATH) else None

def _project(verts_cam: np.ndarray, focal: float, W: int, H: int) -> np.ndarray:
    """Perspective-project camera-frame vertices (m) to pixels."""
    Z = np.clip(verts_cam[:, 2], 1e-3, None)
    u = focal * verts_cam[:, 0] / Z + W / 2.0
    v = focal * verts_cam[:, 1] / Z + H / 2.0
    return np.stack([u, v], axis=1)

SLOT_COLOR = [(0, 220, 255), (255, 140, 0)]

def render_mesh_overlay(video_path: str, wl: dict, out_path: str,
                        max_width: int = 1280, max_seconds: float = 0.0):
    """Draw the projected MANO mesh (shaded wireframe) on every frame."""
    import cv2
    from .io_utils import VideoWriter, ffmpeg_h264
    faces = _faces()
    if faces is None or "verts" not in wl:
        return None
    W, H, fps, focal = wl["meta"][:4]
    W, H = int(W), int(H)
    if focal <= 0:
        focal = 37500.0 * (W / 1920.0)
    scale = min(1.0, max_width / W)
    OW, OH = int(W * scale), int(H * scale)

    writer = VideoWriter(out_path, fps=float(wl["meta"][2]))
    n = len(wl["times"])
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(src_fps / float(wl["meta"][2]))))
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * step)
        ok, frame = cap.read()
        if not ok:
            break
        if max_seconds and wl["times"][i] > max_seconds:
            break
        img = cv2.resize(frame, (OW, OH)) if scale < 1.0 else frame
        overlay = img.copy()
        for s in range(2):
            if not wl["present"][i, s]:
                continue
            Vc = wl["verts"][i, s] + wl["cam_t"][i, s]
            uv = _project(Vc, focal, W, H) * scale
            uv = uv.astype(np.int32)
            col = SLOT_COLOR[s]
            zc = Vc[faces].mean(axis=1)[:, 2]
            order = np.argsort(-zc)  # far first
            for fidx in order[::2]:
                tri = uv[faces[fidx]]
                cv2.fillPoly(overlay, [tri], tuple(int(c * 0.6) for c in col))
        img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)
        for s in range(2):
            if not wl["present"][i, s]:
                continue
            Vc = wl["verts"][i, s] + wl["cam_t"][i, s]
            uv = (_project(Vc, focal, W, H) * scale).astype(np.int32)
            for fidx in range(0, len(faces), 3):
                cv2.polylines(img, [uv[faces[fidx]]], True, SLOT_COLOR[s], 1, cv2.LINE_AA)
        cv2.rectangle(img, (0, 0), (OW, int(0.07 * OH)), (0, 0, 0), -1)
        cv2.putText(img, f"WiLoR MANO mesh  t={wl['times'][i]:.2f}s", (10, int(0.05 * OH)),
                    cv2.FONT_HERSHEY_SIMPLEX, OW / 1600.0 * 0.9, (255, 255, 255), 2)
        writer.write(img)
    cap.release()
    writer.close()
    ffmpeg_h264(out_path)
    return out_path

def export_meshes(wl: dict, odir: str, per_hand_frames: int = 3) -> list:
    """Write real MANO ``.obj`` meshes for a few representative frames per hand."""
    faces = _faces()
    if faces is None or "verts" not in wl:
        return []
    mesh_dir = os.path.join(odir, "mano_meshes")
    written = []
    n = len(wl["times"])
    for s in range(2):
        present_idx = np.where(wl["present"][:, s])[0]
        if len(present_idx) == 0:
            continue
        picks = present_idx[np.linspace(0, len(present_idx) - 1, per_hand_frames).astype(int)]
        for fi in picks:
            V = wl["verts"][fi, s] + wl["cam_t"][fi, s]
            path = os.path.join(mesh_dir, f"hand{s}_f{fi}.obj")
            _write_obj(V, faces, path)
            written.append(path)
    return written

def _write_obj(V, F, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write("# WiLoR MANO hand mesh (778 verts, 1538 faces)\n")
        for v in V:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in F:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

def orientation_quats(wl: dict, slot: int):
    from scipy.spatial.transform import Rotation as Rsc
    go = wl["gorient"][:, slot, :]          # (N,3) axis-angle
    pres = wl["present"][:, slot]
    idx = np.where(pres)[0]
    if len(idx) < 2:
        return None
    go = go.copy()
    for i in range(len(go)):
        if not pres[i]:
            go[i] = go[idx[np.argmin(np.abs(idx - i))]]
    R = Rsc.from_rotvec(go)
    q = R.as_quat()                          # (N,4) xyzw
    return q[:, [3, 0, 1, 2]]                # -> wxyz
