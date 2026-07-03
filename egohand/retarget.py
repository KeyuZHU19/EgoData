from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .config import Config
from .geometry import HandTrajectory

CAM_TO_ROBOT = np.array([
    [0.0, 0.0, 1.0],   # robot_x =  cam_z
    [-1.0, 0.0, 0.0],  # robot_y = -cam_x
    [0.0, -1.0, 0.0],  # robot_z = -cam_y
], dtype=np.float64)

@dataclass
class RetargetResult:
    target_xyz: np.ndarray      # (N,3) commanded EE positions (robot frame)
    achieved_xyz: np.ndarray    # (N,3) realized EE positions
    gripper: np.ndarray         # (N,) gripper opening (m)
    qpos: np.ndarray            # (N, nq) full robot configuration
    mean_track_err: float       # mean ||achieved-target|| (m) -- IK convergence only
    max_track_err: float
    shape_similarity: float = 0.0     # 1 - normalized Umeyama residual, in [0,1]
    axis_corr: Optional[tuple] = None # (corr_x, corr_y, corr_z) human-mapped vs EE
    video_path: Optional[str] = None

def _umeyama(src: np.ndarray, dst: np.ndarray):
    d = src.shape[1]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    cov = (Dc.T @ Sc) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(d)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[-1, -1] = -1
    R = U @ S @ Vt
    var_s = (Sc ** 2).sum() / len(src)
    s = float((D * np.diag(S)).sum() / max(var_s, 1e-12))
    t = mu_d - s * R @ mu_s
    aligned = (s * (R @ src.T).T) + t
    resid = float(np.sqrt(((aligned - dst) ** 2).sum(1).mean()))
    dst_scale = float(np.sqrt((Dc ** 2).sum(1).mean())) + 1e-9
    return aligned, resid / dst_scale

def trajectory_similarity(traj: HandTrajectory, achieved: np.ndarray):
    m = traj.present.astype(bool)
    if m.sum() < 4:
        return 0.0, (0.0, 0.0, 0.0)
    human = (CAM_TO_ROBOT @ traj.xyz_cam[m].T).T
    ee = achieved[m]
    _, nresid = _umeyama(human[:, 1:3], ee[:, 1:3])
    shape = float(np.clip(1.0 - nresid, 0.0, 1.0))
    corr = []
    for c in range(3):
        a, b = human[:, c], ee[:, c]
        corr.append(0.0 if (a.std() < 1e-9 or b.std() < 1e-9)
                    else float(np.corrcoef(a, b)[0, 1]))
    return shape, tuple(round(x, 3) for x in corr)

def map_trajectory(traj: HandTrajectory, cfg: Config) -> np.ndarray:
    """Map a human wrist path (camera frame, m) into the robot workspace box."""
    m = traj.present
    xyz = traj.xyz_cam.copy()
    idx = np.where(m)[0]
    if len(idx) == 0:
        raise ValueError("trajectory has no present frames")
    for c in range(3):
        xyz[:, c] = np.interp(np.arange(len(xyz)), idx, xyz[idx, c])

    fps = _traj_fps(traj)
    win = int(round(cfg.retarget.traj_smooth_s * fps))
    if win >= 3:
        if win % 2 == 0:
            win += 1
        try:
            from scipy.signal import savgol_filter
            xyz = savgol_filter(xyz, min(win, len(xyz) - (1 - len(xyz) % 2)), 2, axis=0)
        except Exception:
            k = np.ones(win) / win
            xyz = np.stack([np.convolve(xyz[:, c], k, mode="same") for c in range(3)], axis=1)

    dwin = int(round(cfg.retarget.depth_smooth_s * fps))
    if dwin >= 3:
        if dwin % 2 == 0:
            dwin += 1
        k = np.ones(dwin) / dwin
        z = xyz[:, 2]
        z_lp = np.convolve(np.pad(z, (dwin, dwin), mode="edge"), k, mode="same")[dwin:-dwin]
        xyz[:, 2] = z_lp
    zc = float(np.median(xyz[:, 2]))
    xyz[:, 2] = zc + (xyz[:, 2] - zc) * float(cfg.retarget.depth_gain)

    robot = (CAM_TO_ROBOT @ xyz.T).T
    lo, hi = np.percentile(robot, 2, axis=0), np.percentile(robot, 98, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    ws = np.array(cfg.retarget.workspace_xyz)
    scale = float(min(cfg.retarget.motion_gain, np.min(ws / span)))
    centred = (robot - (lo + hi) / 2.0) * scale
    base = np.array(cfg.retarget.base_xyz)
    return centred + base

def _downward_orientation():
    """SO3 with the EE z-axis pointing toward the table (-world z)."""
    import mink
    R = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float64)
    return mink.SO3.from_matrix(R)

def _target_orientations(traj, cfg, base_rot):
    import mink
    from scipy.spatial.transform import Rotation as Rsc
    q = traj.quat.copy()                       # (N,4) wxyz
    pres = traj.present
    idx = np.where(pres)[0]
    if len(idx) < 2:
        return [base_rot] * len(q)
    ref = int(idx[0])
    q_xyzw = q[:, [1, 2, 3, 0]]
    for i in range(len(q)):
        if not pres[i]:
            j = idx[np.argmin(np.abs(idx - i))]
            q_xyzw[i] = q_xyzw[j]
    R = Rsc.from_quat(q_xyzw)
    Rref = Rsc.from_quat(q_xyzw[ref])
    rel = (R * Rref.inv()).as_rotvec()         # (N,3) delta rotation vectors
    fps = _traj_fps(traj)
    win = max(3, int(round(cfg.retarget.ori_smooth_s * fps)))
    k = np.ones(win) / win
    rel = np.stack([np.convolve(rel[:, c], k, mode="same") for c in range(3)], axis=1)
    ang = np.linalg.norm(rel, axis=1, keepdims=True)
    scale = np.minimum(1.0, cfg.retarget.max_tilt_rad / np.clip(ang, 1e-6, None))
    rel = rel * scale
    rate = np.deg2rad(cfg.retarget.ori_rate_limit_deg)
    for i in range(1, len(rel)):
        d = rel[i] - rel[i - 1]
        dn = np.linalg.norm(d)
        if dn > rate:
            rel[i] = rel[i - 1] + d * (rate / dn)
    C = CAM_TO_ROBOT
    base = base_rot.as_matrix()
    out = []
    for i in range(len(q)):
        delta_cam = Rsc.from_rotvec(rel[i]).as_matrix()
        delta_robot = C @ delta_cam @ C.T      # conjugate into robot frame
        out.append(mink.SO3.from_matrix(delta_robot @ base))
    return out

def retarget(traj: HandTrajectory, cfg: Config, out_video: Optional[str] = None,
             render: bool = True) -> RetargetResult:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import mujoco
    import mink
    from robot_descriptions import panda_mj_description

    mjcf = panda_mj_description.MJCF_PATH
    scene = os.path.join(os.path.dirname(mjcf), "scene.xml")
    model = mujoco.MjModel.from_xml_path(scene if os.path.exists(scene) else mjcf)
    data = mujoco.MjData(model)

    ee_name, ee_type = _find_ee_frame(model)
    configuration = mink.Configuration(model)
    try:
        mujoco.mj_resetDataKeyframe(model, data, 0)
        configuration.update(data.qpos)
    except Exception:
        configuration.update_from_keyframe("home") if _has_key(model, "home") else configuration.update()

    o_cost = cfg.retarget.orientation_cost if cfg.retarget.use_orientation else 0.3
    ee_task = mink.FrameTask(frame_name=ee_name, frame_type=ee_type,
                             position_cost=1.0, orientation_cost=o_cost, lm_damping=1.0)
    posture_task = mink.PostureTask(model, cost=1e-2)
    posture_task.set_target_from_configuration(configuration)
    tasks = [ee_task, posture_task]

    target = map_trajectory(traj, cfg)
    n = len(target)
    fps = cfg.retarget.render_fps
    dt = 1.0 / max(1e-6, _traj_fps(traj))
    rot = _downward_orientation()
    orientations = _target_orientations(traj, cfg, rot) if cfg.retarget.use_orientation else None

    grip_act = _find_actuator(model, ["actuator8", "finger", "hand"])
    grip_open, grip_close = 255.0, 0.0      # menagerie panda uses a 0..255 tendon ctrl
    if grip_act is None:
        grip_open, grip_close = 0.04, 0.0

    achieved = np.zeros((n, 3))
    qpos_log = np.zeros((n, model.nq))
    grip_log = np.zeros(n)

    renderer = None
    writer = None
    if render and out_video:
        from .io_utils import VideoWriter
        renderer = mujoco.Renderer(model, height=cfg.retarget.render_h,
                                   width=cfg.retarget.render_w, max_geom=8000)
        writer = VideoWriter(out_video, fps=fps)
        cam = _make_camera()

    solver = _pick_solver()
    for i in range(n):
        rot_i = orientations[i] if orientations is not None else rot
        ee_task.set_target(mink.SE3.from_rotation_and_translation(rot_i, target[i]))
        for _ in range(cfg.retarget.ik_max_iters // 4 + 1):
            vel = mink.solve_ik(configuration, tasks, dt, solver, cfg.retarget.ik_damping)
            configuration.integrate_inplace(vel, dt)
        data.qpos[:] = configuration.q
        closed = bool(traj.closed[i]) if i < len(traj.closed) else False
        g = grip_close if closed else grip_open
        if grip_act is not None:
            data.ctrl[grip_act] = g
        mujoco.mj_forward(model, data)
        if ee_type == "site":
            achieved[i] = data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_name)]
        else:
            achieved[i] = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_name)]
        qpos_log[i] = data.qpos
        grip_log[i] = g

        if renderer is not None:
            renderer.update_scene(data, camera=cam)
            _draw_markers(renderer.scene, target, achieved, i)
            frame = renderer.render()
            frame = _annotate(frame, traj, i, target[i], achieved[i])
            import cv2
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    if writer is not None:
        writer.close()
    if renderer is not None:
        renderer.close()

    err = np.linalg.norm(achieved - target, axis=1)
    shape, axis_corr = trajectory_similarity(traj, achieved)
    return RetargetResult(
        target_xyz=target, achieved_xyz=achieved, gripper=grip_log, qpos=qpos_log,
        mean_track_err=float(err.mean()), max_track_err=float(err.max()),
        shape_similarity=shape, axis_corr=axis_corr,
        video_path=out_video if render else None,
    )

def _traj_fps(traj: HandTrajectory) -> float:
    t = traj.times
    if len(t) > 1:
        return 1.0 / float(np.median(np.diff(t)))
    return 30.0

def _find_ee_frame(model):
    """Return (frame_name, frame_type) for the end-effector to track."""
    import mujoco
    sites = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, i) for i in range(model.nsite)]
    for pref in ("attachment_site", "tcp", "pinch", "grip", "ee"):
        for nm in sites:
            if nm and pref in nm:
                return nm, "site"
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(model.nbody)]
    for pref in ("hand", "gripper", "wrist", "link7"):
        for nm in bodies:
            if nm and pref in nm:
                return nm, "body"
    return bodies[-1], "body"

def _has_key(model, name) -> bool:
    import mujoco
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, name) >= 0

def _find_actuator(model, prefs) -> Optional[int]:
    import mujoco
    for i in range(model.nu):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""
        for p in prefs:
            if p in nm:
                return i
    return None

def _pick_solver() -> str:
    for s in ("quadprog", "daqp", "osqp"):
        try:
            __import__(s)
            return s
        except Exception:
            continue
    return "quadprog"

def _draw_markers(scene, target, achieved, i):
    """Overlay the commanded human path (red) and the realized EE point (green)."""
    import mujoco
    eye = np.eye(3).flatten()
    a = max(0, i - 60)
    for k in range(a, i + 1):
        if scene.ngeom >= scene.maxgeom:
            break
        frac = (k - a) / max(1, (i - a))
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([0.006, 0, 0]), target[k].astype(np.float64), eye,
                            np.array([0.9, 0.2, 0.2, 0.25 + 0.5 * frac], np.float32))
        scene.ngeom += 1
    for pos, col, r in ((target[i], (0.95, 0.1, 0.1, 1.0), 0.018),
                        (achieved[i], (0.1, 0.9, 0.2, 0.9), 0.014)):
        if scene.ngeom >= scene.maxgeom:
            break
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE,
                            np.array([r, 0, 0]), np.asarray(pos, np.float64), eye,
                            np.array(col, np.float32))
        scene.ngeom += 1

def _make_camera():
    import mujoco
    cam = mujoco.MjvCamera()
    cam.azimuth = 135
    cam.elevation = -25
    cam.distance = 2.0
    cam.lookat[:] = [0.4, 0.0, 0.25]
    return cam

def _annotate(frame, traj, i, target, achieved):
    import cv2
    f = np.ascontiguousarray(frame)
    cv2.rectangle(f, (0, 0), (f.shape[1], 54), (20, 20, 20), -1)
    cv2.putText(f, f"Franka retarget  t={traj.times[i]:.2f}s", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    state = "CONTACT" if (i < len(traj.closed) and traj.closed[i]) else "open"
    err = float(np.linalg.norm(achieved - target))
    cv2.putText(f, f"gripper:{state}  track_err={err*1000:.0f}mm", (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    return f
