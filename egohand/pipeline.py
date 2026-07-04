from __future__ import annotations

import os
import time
from typing import Optional

import numpy as np

from .config import Config
from .hands import HandTracker
from . import signals as S
from . import segment as SEG
from . import geometry as G
from . import caption as CAP
from . import viz as V
from .io_utils import save_json, iter_frames, VideoWriter, probe

def _log(msg: str):
    print(f"[egohand] {msg}", flush=True)

def make_valid_clips_video(video_path: str, tree: SEG.SegmentTree, out_path: str,
                           max_width: int = 1280):
    import shutil
    import subprocess
    spans = [(a.start_s, a.end_s) for a in tree.valid_activities()]
    if not spans:
        return None
    if shutil.which("ffmpeg"):
        sel = "+".join(f"between(t,{s:.3f},{e:.3f})" for s, e in spans)
        vf = (f"select='{sel}',setpts=N/FRAME_RATE/TB,"
              f"scale='min({max_width},iw)':-2")
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
                 "-vf", vf, "-an", "-c:v", "libx264", "-crf", "23",
                 "-preset", "veryfast", "-pix_fmt", "yuv420p", out_path],
                check=True)
            return out_path
        except Exception as e:
            _log(f"    ffmpeg valid-clips failed ({e}); falling back to OpenCV")
    meta = probe(video_path)
    writer = VideoWriter(out_path, fps=meta.fps)
    n = 0
    for _, t, frame in iter_frames(video_path, sample_fps=0):
        if any(s <= t <= e for s, e in spans):
            writer.write(frame)
            n += 1
    writer.close()
    return out_path if n else None

def annotate_video(video_path: str, cfg: Config, out_dir: str,
                   do_caption: bool = True, do_overlay: bool = True,
                   do_retarget: bool = False, do_traj_plot: bool = True) -> dict:
    name = os.path.splitext(os.path.basename(video_path))[0]
    odir = os.path.join(out_dir, name)
    os.makedirs(odir, exist_ok=True)
    t0 = time.time()

    _log(f"=== annotating {name} ===")
    _log("1/6 hand tracking + manipulation-state signals ...")
    with HandTracker(cfg) as tracker:
        track = tracker.track(video_path)
    sig = S.compute(track, cfg)
    _log(f"    {track.n} sampled frames @ {track.sample_fps:.1f} fps; "
         f"hand-present {100*track.present.any(1).mean():.0f}%")

    _log("2/6 hierarchical segmentation ...")
    scene_bounds = None
    if cfg.segment.scene_method == "clip":
        from . import scenes as SC
        scene_bounds = SC.scene_boundaries(video_path, sig.times, cfg)
        _log(f"    scene boundaries (CLIP + change-point): "
             f"{'ok' if scene_bounds else 'unavailable, falling back to histogram'}")
    tree = SEG.segment(sig, cfg, scene_bounds=scene_bounds)
    _log(f"    scenes={len(tree.scenes)} activities={len(tree.activities)} "
         f"(valid={len(tree.valid_activities())}) primitives={len(tree.primitives)}")

    _log("3/6 hand geometry + trajectories ...")
    trajs = G.extract(track, sig, cfg)
    G.save_trajectory_csv(trajs, os.path.join(odir, "trajectory.csv"))
    _log(f"    {len(trajs)} hand trajectories")

    wl = None
    wilor_info = None
    from . import wilor as WL
    wl = WL.load(odir)
    if wl is not None:
        _log("    WiLoR MANO 3D hand: mesh export + overlay + orientation ...")
        objs = WL.export_meshes(wl, odir)
        WL.render_mesh_overlay(video_path, wl, os.path.join(odir, "wilor_mesh_overlay.mp4"))
        wilor_info = {
            "backend": "WiLoR (MANO)", "n_mano_obj": len(objs),
            "mano_mesh_dir": "mano_meshes", "mesh_overlay": "wilor_mesh_overlay.mp4",
            "note": "Real learned MANO 3D hand (pose + 778-vertex mesh) from WiLoR, "
                    "replacing the convex-hull proxy. We keep the tuned palm-normal "
                    "orientation for the robot retarget: WiLoR's global_orient is "
                    "unreliable under the occlusion/fast motion of manipulation and "
                    "degraded tracking. Absolute wrist depth stays monocular-ambiguous "
                    "(Aria-based pipelines like EgoVerse recover it from SLAM depth).",
        }

    ego_summary = None
    if cfg.geometry.ego_motion:
        from . import egomotion as EM
        _log("    camera ego-motion estimation + trajectory stabilization ...")
        try:
            cam = EM.estimate_camera_affine(video_path, track, cfg)
            ego = EM.analyze(track, sig, tree, cam, cfg)
            ego_summary = ego["summary"]
            ego_summary["_has_plot"] = False
            if ego.get("best"):
                V.plot_egomotion(ego["best"], os.path.join(odir, "viz_egomotion.png"),
                                 title=name)
                ego_summary["_has_plot"] = True
            _log(f"    stabilized {ego_summary['n_stabilized']}/{ego_summary['n_activities']} "
                 f"activities (mean cam move {ego_summary['mean_camera_motion_per_frame']:.4f}/frame)")
        except Exception as e:
            _log(f"    ego-motion skipped: {e}")

    mesh_files = []
    if cfg.geometry.enable_mesh:
        from . import mesh as MESH
        _log(f"    hand mesh export (backend={cfg.geometry.mesh_backend}) ...")
        mesh_files = MESH.extract_meshes(track, sig, tree, cfg, odir,
                                         backend=cfg.geometry.mesh_backend)
        _log(f"    wrote {len(mesh_files)} mesh OBJ files")

    desc = {"video_summary": {}, "granularities": ["video", "activity", "primitive"]}
    if do_caption:
        _log("4/6 language description ...")
        captioner = CAP.build_captioner(cfg)
        desc = CAP.describe(video_path, track, sig, tree, cfg, captioner)
        del captioner
    else:
        desc = CAP.describe(video_path, track, sig, tree, cfg, captioner=None)
        _log("4/6 language description (template, VLM disabled) ...")

    np.savez_compressed(
        os.path.join(odir, "signals.npz"),
        times=sig.times, present=sig.present, wrist=sig.wrist, speed=sig.speed,
        pinch=sig.pinch, closed=sig.closed, state=sig.state, activity=sig.activity,
        luma=sig.luma, motion=sig.motion,
    )

    _log("5/6 visualization ...")
    if do_traj_plot:
        V.plot_timeline(sig, tree, os.path.join(odir, "viz_timeline.png"), title=name)
        if trajs:
            V.plot_trajectory_3d(trajs, os.path.join(odir, "viz_trajectory.png"), title=name)
    if do_overlay:
        ov = os.path.join(odir, "viz_overlay.mp4")
        V.render_overlay(video_path, track, sig, tree, cfg, ov)
        from .io_utils import ffmpeg_h264
        ffmpeg_h264(ov)   # compress the mp4v writer output to portable H.264
    valid_clip = make_valid_clips_video(video_path, tree,
                                        os.path.join(odir, "valid_clips.mp4"))

    retarget_info = None
    if do_retarget and trajs:
        _log("6/6 MuJoCo Franka retargeting ...")
        retarget_info = _do_retarget(trajs, sig, cfg, odir)

    annotation = _assemble(video_path, cfg, track, sig, tree, trajs, desc,
                           valid_clip, retarget_info, odir)
    if mesh_files:
        annotation["geometry"]["mesh_dir"] = "meshes"
        annotation["geometry"]["n_mesh_files"] = len(mesh_files)
    if ego_summary is not None:
        has_plot = ego_summary.pop("_has_plot", False)
        annotation["egomotion"] = ego_summary
        if has_plot:
            annotation["artifacts"]["egomotion_plot"] = "viz_egomotion.png"
    if wilor_info is not None:
        annotation["hand3d_wilor"] = wilor_info
        annotation["artifacts"]["mano_mesh_overlay"] = wilor_info["mesh_overlay"]
        annotation["geometry"]["mano_mesh_dir"] = wilor_info["mano_mesh_dir"]
    save_json(annotation, os.path.join(odir, "annotation.json"))
    _log(f"done in {time.time()-t0:.1f}s -> {odir}/annotation.json")
    return annotation

def _do_retarget(trajs, sig, cfg, odir):
    from . import retarget as RT
    def _motion(t):
        if not t.present.any():
            return 0.0
        uv = t.uv[t.present]
        return float(np.linalg.norm(uv.max(0) - uv.min(0)))
    order = sorted(trajs, key=lambda t: -_motion(t))
    hands_out = []
    primary = None
    for k, traj in enumerate(order):
        if k > 0 and traj.present.mean() < 0.5:
            continue
        suffix = "" if k == 0 else f"_{traj.label}"
        vid = os.path.join(odir, f"retarget_franka{suffix}.mp4")
        plot = os.path.join(odir, f"viz_retarget{suffix}.png")
        res = RT.retarget(traj, cfg, out_video=vid, render=True)
        _plot_retarget(traj, res, plot)
        from .io_utils import ffmpeg_h264
        ffmpeg_h264(vid)
        _log(f"    Franka [{traj.label}] shape-sim={res.shape_similarity:.3f} "
             f"axis_corr={res.axis_corr}  (IK err mean={res.mean_track_err*1000:.1f}mm)")
        info = {
            "hand_used": traj.label,
            "shape_similarity": round(res.shape_similarity, 3),
            "axis_corr": list(res.axis_corr) if res.axis_corr else None,
            "mean_track_err_mm": round(res.mean_track_err * 1000, 2),
            "max_track_err_mm": round(res.max_track_err * 1000, 2),
            "video": os.path.basename(vid), "plot": os.path.basename(plot),
            "n_frames": int(len(res.target_xyz)),
        }
        hands_out.append(info)
        if k == 0:
            primary = info
    return {
        "robot": cfg.retarget.robot,
        "orientation": "6-DoF (wrist)" if cfg.retarget.use_orientation else "fixed-down",
        "hand_used": primary["hand_used"],
        "shape_similarity": primary["shape_similarity"],
        "axis_corr": primary["axis_corr"],
        "mean_track_err_mm": primary["mean_track_err_mm"],
        "max_track_err_mm": primary["max_track_err_mm"],
        "video": primary["video"],
        "plot": primary["plot"],
        "n_frames": primary["n_frames"],
        "hands": hands_out,
    }

def _plot_retarget(traj, res, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    t, a = res.target_xyz, res.achieved_xyz
    ax.plot(t[:, 0], t[:, 1], t[:, 2], label="human (mapped target)", lw=2)
    ax.plot(a[:, 0], a[:, 1], a[:, 2], label="Franka EE (achieved)", lw=1.5, ls="--")
    ax.set_title("Retargeted trajectory (robot frame)")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.legend(fontsize=8)
    ax2 = fig.add_subplot(1, 2, 2)
    err = np.linalg.norm(a - t, axis=1) * 1000
    ax2.plot(traj.times[:len(err)], err, color="tab:red", label="tracking error")
    ax2b = ax2.twinx()
    ax2b.plot(traj.times[:len(res.gripper)], res.gripper, color="tab:blue",
              alpha=0.6, label="gripper")
    ax2.set_xlabel("time (s)"); ax2.set_ylabel("error (mm)"); ax2b.set_ylabel("gripper ctrl")
    ax2.set_title(f"shape-sim {res.shape_similarity:.2f} · axis-corr {res.axis_corr} · "
                  f"IK err {res.mean_track_err*1000:.1f}mm")
    ax2.legend(fontsize=8, loc="upper left"); ax2b.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(out_path, dpi=110); plt.close(fig)

def _assemble(video_path, cfg, track, sig, tree, trajs, desc, valid_clip,
              retarget_info, odir) -> dict:
    meta = track.meta
    scenes = []
    for sc in tree.scenes:
        scenes.append({
            "index": sc.index, "start_s": round(sc.start_s, 3), "end_s": round(sc.end_s, 3),
            "valid": sc.valid, "n_activities": len(sc.children), "stats": sc.stats,
        })
    activities = []
    for a in tree.activities:
        cap = a.stats.get("caption", {})
        activities.append({
            "index": a.index, "scene": a.parent,
            "start_s": round(a.start_s, 3), "end_s": round(a.end_s, 3),
            "duration_s": round(a.dur_s, 3), "valid": a.valid,
            "stats": {k: v for k, v in a.stats.items() if k != "caption"},
            "description": cap.get("text", ""),
            "semantic": cap.get("semantic", {}),
            "grounded": cap.get("grounded", {}),
            "primitives": a.children,
        })
    primitives = []
    for p in tree.primitives:
        primitives.append({
            "index": p.index, "activity": p.parent,
            "start_s": round(p.start_s, 3), "end_s": round(p.end_s, 3),
            "state": p.label, "phrase": p.stats.get("phrase", p.label), "valid": p.valid,
        })
    hands = [{"slot": t.slot, "label": t.label,
              "present_frac": round(float(t.present.mean()), 3),
              "n_samples": int(t.present.sum())} for t in trajs]

    out = {
        "video": {
            "path": video_path, "name": os.path.splitext(os.path.basename(video_path))[0],
            "width": meta.width, "height": meta.height, "fps": meta.fps,
            "duration_s": round(meta.duration_s, 2), "n_frames": meta.n_frames,
            "sample_fps": sig.fps,
        },
        "config": cfg.to_dict(),
        "summary": desc.get("video_summary", {}),
        "segmentation": {"scenes": scenes, "activities": activities, "primitives": primitives},
        "geometry": {
            "trajectory_csv": "trajectory.csv", "signals_npz": "signals.npz", "hands": hands,
            "notes": "xyz_cam is a metric 3D wrist path lifted from apparent hand scale; "
                     "quat is a palm-frame 6-DoF orientation.",
        },
        "artifacts": {
            "overlay_video": "viz_overlay.mp4",
            "timeline": "viz_timeline.png",
            "trajectory_plot": "viz_trajectory.png",
            "valid_clips_video": os.path.basename(valid_clip) if valid_clip else None,
        },
    }
    if retarget_info:
        out["retarget"] = retarget_info
        out["artifacts"]["retarget_video"] = retarget_info["video"]
    return out
