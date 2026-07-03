from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from .config import Config
from .hands import HandTrack
from .signals import Signals
from .segment import SegmentTree

def _write_obj(vertices: np.ndarray, faces: np.ndarray, path: str, comment: str = ""):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        if comment:
            f.write(f"# {comment}\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for tri in faces:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")

def landmark_hull_mesh(world21: np.ndarray, path: str) -> Optional[str]:
    """Convex-hull mesh of the 21 metric world landmarks (meters)."""
    pts = np.asarray(world21, dtype=np.float64)
    if not np.isfinite(pts).all() or len(pts) < 4:
        return None
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(pts)
        _write_obj(pts, hull.simplices, path, "EgoHand landmark-hull hand mesh proxy")
        return path
    except Exception:
        return None

class HaMeRMesh:
    """High-fidelity MANO mesh via HaMeR (optional, heavy)."""

    def __init__(self, cfg: Config):
        try:
            import hamer  # noqa: F401
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "HaMeR backend requested but `hamer` is not installed. "
                "See docs/MESH.md for setup, or use the default 'landmark' backend."
            ) from e
        self.cfg = cfg
        raise NotImplementedError(
            "HaMeR weights/setup required; see docs/MESH.md. "
            "Use the 'landmark' backend for a dependency-free mesh."
        )

def extract_meshes(track: HandTrack, sig: Signals, tree: SegmentTree, cfg: Config,
                   out_dir: str, backend: str = "landmark", per_activity: int = 1) -> List[str]:
    """Export hand meshes for representative frames of each valid activity."""
    if backend == "hamer":
        HaMeRMesh(cfg)  # raises with guidance
    mesh_dir = os.path.join(out_dir, "meshes")
    written: List[str] = []
    for a in tree.valid_activities():
        idxs = np.linspace(a.start_f, a.end_f - 1, per_activity + 1)[:-1].astype(int)
        for fi in idxs:
            for s in range(2):
                if not track.present[fi, s]:
                    continue
                w = track.world[fi, s]
                p = os.path.join(mesh_dir, f"act{a.index}_f{fi}_{track.slot_label(s)}.obj")
                if landmark_hull_mesh(w, p):
                    written.append(p)
    return written
