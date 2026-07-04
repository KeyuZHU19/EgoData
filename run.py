#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys

from egohand.config import Config, short_preset, long_preset
from egohand.pipeline import annotate_video

SHORT_NAMES = {"short1", "short2"}

def build_config(args) -> Config:
    name = os.path.splitext(os.path.basename(args.video))[0]
    if args.preset == "auto":
        cfg = short_preset() if name in SHORT_NAMES else long_preset()
    elif args.preset == "short":
        cfg = short_preset()
    else:
        cfg = long_preset()
    if args.sample_fps:
        cfg.sample_fps = args.sample_fps
    if args.max_frames:
        cfg.max_frames = args.max_frames
    if args.caption_backend:
        cfg.caption.backend = args.caption_backend
    cfg.geometry.enable_mesh = args.mesh
    cfg.geometry.mesh_backend = args.mesh_backend
    return cfg

def main():
    ap = argparse.ArgumentParser(description="EgoHand annotation pipeline")
    ap.add_argument("--video", required=True, help="path to the input video")
    ap.add_argument("--out", default="outputs", help="output root directory")
    ap.add_argument("--preset", choices=["auto", "short", "long"], default="auto")
    ap.add_argument("--sample-fps", type=float, default=0.0, help="override detection fps")
    ap.add_argument("--max-frames", type=int, default=0, help="debug: limit sampled frames")
    ap.add_argument("--caption-backend", choices=["auto", "qwen", "template", "none"],
                    default="", help="language backend (default from config)")
    ap.add_argument("--no-caption", action="store_true", help="skip VLM, grounded template only")
    ap.add_argument("--no-overlay", action="store_true", help="skip overlay video render")
    ap.add_argument("--retarget", action="store_true", help="MuJoCo Franka retargeting (short clips)")
    ap.add_argument("--mesh", action="store_true", help="export hand mesh (optional / 选做)")
    ap.add_argument("--mesh-backend", choices=["landmark", "hamer"], default="landmark",
                    help="mesh backend: landmark (light) or hamer (heavy)")
    args = ap.parse_args()

    if not os.path.exists(args.video):
        print(f"error: video not found: {args.video}", file=sys.stderr)
        sys.exit(1)

    cfg = build_config(args)
    if args.no_caption:
        cfg.caption.backend = "template"

    annotate_video(
        args.video, cfg, args.out,
        do_caption=not args.no_caption,
        do_overlay=not args.no_overlay,
        do_retarget=args.retarget,
    )

if __name__ == "__main__":
    main()
