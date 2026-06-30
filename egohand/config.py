from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class HandConfig:
    """MediaPipe HandLandmarker settings."""
    model_path: str = "models/hand_landmarker.task"
    num_hands: int = 2
    min_detection_confidence: float = 0.30
    min_presence_confidence: float = 0.30
    min_tracking_confidence: float = 0.30
    track_coast_s: float = 0.5             # max time to keep coasting an occluded hand
    track_gate: float = 0.18               # association/flow gate (frac of frame)
    track_optflow: bool = True             # use optical-flow bridging during coast

@dataclass
class SignalConfig:
    """Smoothing / normalization for the manipulation-state signal."""
    smooth_window_s: float = 0.20          # temporal median+gaussian smoothing window
    pinch_close_ratio: float = 0.45        # thumb-index dist / hand-scale below this => pinch/grasp
    pinch_open_ratio: float = 0.75         # hysteresis upper threshold for release
    move_speed_thresh: float = 0.020       # wrist speed (frac of frame / s) above this => transport
    still_speed_thresh: float = 0.008      # below this => static manipulation / idle
    dark_luma_thresh: float = 35.0         # mean luma below this => invalid (too dark)

@dataclass
class SegmentConfig:
    """Hierarchical temporal segmentation thresholds."""
    scene_method: str = "clip"             # "clip" (CLIP emb + change-point) | "hist"
    scene_model: str = "openai/clip-vit-base-patch32"
    scene_embed_fps: float = 2.0           # frame rate for scene embedding
    scene_cpd_penalty: float = 5.0         # ruptures KernelCPD penalty (higher => fewer scenes)
    scene_hist_corr_thresh: float = 0.55   # (hist fallback) correlation below => candidate cut
    scene_min_len_s: float = 4.0
    activity_min_len_s: float = 1.2
    activity_merge_gap_s: float = 0.6      # merge bouts separated by gaps shorter than this
    primitive_min_len_s: float = 0.25
    valid_min_hand_frac: float = 0.40      # fraction of frames in a clip that must contain a hand
    valid_min_len_s: float = 0.6

@dataclass
class CaptionConfig:
    """Language-description settings."""
    backend: str = "auto"                  # "auto" | "qwen" | "template" | "none"
    language: str = "zh"                   # "zh" (Chinese) | "en" description language
    model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct"
    max_new_tokens: int = 96
    frames_per_segment: int = 3            # frames sampled per segment for the VLM
    device: str = "cuda"

@dataclass
class GeometryConfig:
    """Geometry / trajectory extraction."""
    enable_mesh: bool = False              # hand mesh export (optional / 选做)
    mesh_backend: str = "landmark"         # "landmark" (light) | "hamer" (heavy)
    ego_motion: bool = True                # estimate camera motion + stabilize trajectory
    trajectory_smooth_s: float = 0.15
    focal_ratio: float = 0.90

@dataclass
class RetargetConfig:
    """MuJoCo Franka retargeting (short videos only)."""
    robot: str = "panda"                   # "panda" (Franka)
    workspace_xyz: tuple = (0.55, 0.40, 0.45)   # metric extent = an UPPER BOUND, not a fill target
    base_xyz: tuple = (0.45, 0.0, 0.35)         # where the trajectory is centered in robot frame
    motion_gain: float = 1.6                    # fixed metric gain (faithful: a still hand stays still)
    depth_smooth_s: float = 0.80                # extra low-pass window on the depth channel
    depth_gain: float = 0.55                    # attenuation of the (unreliable) depth excursion
    ik_damping: float = 1e-2
    ik_max_iters: int = 80          # inner IK iterations budget (keeps up with fast reaches)
    traj_smooth_s: float = 0.40            # low-pass on the mapped target path (anti-jitter)
    use_orientation: bool = True           # drive EE orientation from wrist 6-DoF (else fixed down)
    orientation_cost: float = 0.3          # IK weight on orientation (keep position tight)
    max_tilt_rad: float = 1.2              # clamp hand-rotation delta for stability
    ori_smooth_s: float = 0.30             # low-pass window on the wrist-orientation signal
    ori_rate_limit_deg: float = 2.5        # max EE orientation change per frame (anti high-freq jitter)
    render_w: int = 640
    render_h: int = 480
    render_fps: int = 30

@dataclass
class Config:
    sample_fps: float = 15.0               # detection rate; <=0 means native fps
    max_frames: int = 0                    # 0 = no limit (debug aid)
    overlay_max_width: int = 1280          # downscale overlay output to bound file size
    overlay_gap_fill_s: float = 0.16       # bridge only very short dropouts
    overlay_gap_jump: float = 0.06         # ...and only if the wrist barely moved (norm coords)
    overlay_smooth_s: float = 0.12         # temporal smoothing of drawn landmarks
    overlay_min_score: float = 0.5         # drop low-confidence detections (ghost removal)
    hand: HandConfig = field(default_factory=HandConfig)
    signal: SignalConfig = field(default_factory=SignalConfig)
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    caption: CaptionConfig = field(default_factory=CaptionConfig)
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    retarget: RetargetConfig = field(default_factory=RetargetConfig)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

def short_preset() -> Config:
    """Fast, high-temporal-resolution preset for the short tabletop clips."""
    c = Config()
    c.sample_fps = 30.0
    return c

def long_preset() -> Config:
    """Throughput preset for the 5-minute kitchen videos."""
    c = Config()
    c.sample_fps = 20.0   # finer temporal resolution -> smoother overlay + better boundaries
    return c
