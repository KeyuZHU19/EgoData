#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(HERE, "report", "assets")
os.makedirs(ASSETS, exist_ok=True)
W, H, FPS = 1280, 720, 15
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
MONO_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

def capture_log():
    """Run the pipeline on a slice of long1 and capture clean log lines."""
    env = dict(os.environ, MUJOCO_GL="egl")
    cmd = [sys.executable, "run.py", "--video", "../egodata/long1.mp4",
           "--out", "outputs_screencast", "--max-frames", "600", "--no-overlay"]
    proc = subprocess.run(cmd, cwd=HERE, env=env, capture_output=True, text=True)
    raw = (proc.stdout + "\n" + proc.stderr).splitlines()
    lines = []
    for ln in raw:
        ln = ln.replace("\r", "").rstrip()
        if not ln:
            continue
        if re.search(r"EGL|GL version|XNNPACK|inference_feedback|landmark_proj|absl::Init|"
                     r"Feedback manager|TfLite|WARNING: All log", ln):
            continue
        if ln.startswith("[egohand]") or "Loading" in ln or "track long1" in ln or \
           "it/s" in ln or "f/s" in ln:
            if "f/s" in ln or "it/s" in ln:
                m = re.search(r"(\d+)%", ln)
                if m and int(m.group(1)) % 12 != 0:
                    continue
                ln = re.sub(r"\s+", " ", ln).strip()
            lines.append(ln)
    return lines[:60] or ["[egohand] (log capture empty)"]

def term_frames(lines, writer):
    fnt = ImageFont.truetype(MONO, 19)
    fnt_b = ImageFont.truetype(MONO_B, 19)
    head = "$ python run.py --video egodata/long1.mp4 --out outputs"
    shown = []
    for k in range(0, len(head) + 1, 3):
        img = Image.new("RGB", (W, H), (11, 11, 18))
        d = ImageDraw.Draw(img)
        d.text((24, 18), "EgoHand — long1 annotation run", font=fnt_b, fill=(120, 200, 255))
        d.text((24, 60), head[:k] + "_", font=fnt, fill=(180, 255, 180))
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    for ln in lines:
        shown.append(ln)
        shown = shown[-26:]
        for _ in range(max(3, int(FPS * 0.28))):
            img = Image.new("RGB", (W, H), (11, 11, 18))
            d = ImageDraw.Draw(img)
            d.text((24, 18), "EgoHand — long1 annotation run", font=fnt_b, fill=(120, 200, 255))
            d.text((24, 60), head, font=fnt, fill=(90, 160, 90))
            y = 100
            for s in shown:
                col = (235, 235, 120) if s.startswith("[egohand]") else (200, 200, 210)
                d.text((24, y), s[:118], font=fnt, fill=col)
                y += 23
            writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))

def image_card(path, title, seconds, writer):
    if not os.path.exists(path):
        return
    fnt_b = ImageFont.truetype(MONO_B, 24)
    base = Image.open(path).convert("RGB")
    scale = min((W - 80) / base.width, (H - 140) / base.height)
    base = base.resize((int(base.width * scale), int(base.height * scale)))
    for _ in range(int(FPS * seconds)):
        img = Image.new("RGB", (W, H), (245, 245, 248))
        d = ImageDraw.Draw(img)
        d.text((30, 18), title, font=fnt_b, fill=(20, 60, 110))
        img.paste(base, ((W - base.width) // 2, 120))
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))

def overlay_snippet(path, title, seconds, writer):
    if not os.path.exists(path):
        return
    fnt_b = ImageFont.truetype(MONO_B, 24)
    cap = cv2.VideoCapture(path)
    n = int(seconds * FPS)
    cnt = 0
    while cnt < n:
        ok, fr = cap.read()
        if not ok:
            break
        scale = min((W - 80) / fr.shape[1], (H - 140) / fr.shape[0])
        fr = cv2.resize(fr, (int(fr.shape[1] * scale), int(fr.shape[0] * scale)))
        canvas = np.full((H, W, 3), 248, np.uint8)
        y0 = 120
        x0 = (W - fr.shape[1]) // 2
        canvas[y0:y0 + fr.shape[0], x0:x0 + fr.shape[1]] = fr
        img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(img)
        d.text((30, 18), title, font=fnt_b, fill=(20, 60, 110))
        writer.write(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
        cnt += 1
    cap.release()

def main():
    print("[screencast] capturing real run log on long1 ...")
    lines = capture_log()
    out = os.path.join(ASSETS, "long1_screencast.mp4")
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    term_frames(lines, writer)
    image_card(os.path.join(HERE, "outputs", "long1", "viz_timeline.png"),
               "Result: hierarchical segmentation timeline (long1)", 5, writer)
    overlay_snippet(os.path.join(HERE, "outputs", "long1", "viz_overlay.mp4"),
                    "Result: annotated overlay (long1)", 8, writer)
    writer.release()
    h264 = out.replace(".mp4", "_h264.mp4")
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", out,
                        "-c:v", "libx264", "-crf", "26", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", h264], check=True)
        os.replace(h264, out)
    except Exception as e:
        print("  ffmpeg recompress skipped:", e)
    print("wrote", out, f"({os.path.getsize(out)//1024} KB)")

if __name__ == "__main__":
    main()
