#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import shutil
import subprocess
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "outputs")
REPORT = os.path.join(HERE, "report")
STAGE = os.path.join(HERE, "dist", "ZhuKeyu")
VIDEOS = ["short1", "short2", "long1", "long2", "long3"]

STILLS = ["annotation.json", "trajectory.csv", "signals.npz",
          "viz_timeline.png", "viz_trajectory.png", "viz_retarget.png"]
CLIPS = ["viz_overlay.mp4", "valid_clips.mp4", "retarget_franka.mp4"]

def transcode(src, dst, width=1280, crf=28):
    """Compress an mp4 with libx264; fall back to a copy if ffmpeg fails."""
    if os.path.exists(dst) and os.path.getmtime(dst) >= os.path.getmtime(src):
        print("  (cached)", os.path.basename(dst))
        return True
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
             "-vf", f"scale='min({width},iw)':-2", "-c:v", "libx264",
             "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", dst],
            check=True)
        return True
    except Exception as e:
        print("  transcode failed, copying raw:", e)
        shutil.copy2(src, dst)
        return False

def human(n):
    for u in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.0f}{u}"
        n /= 1024
    return f"{n:.0f}TB"

def build():
    os.makedirs(STAGE, exist_ok=True)

    pdf = os.path.join(REPORT, "ZhuKeyu.pdf")
    if os.path.exists(pdf):
        shutil.copy2(pdf, os.path.join(STAGE, "ZhuKeyu.pdf"))
    for fg in ["pipeline_main.png"]:
        p = os.path.join(REPORT, fg)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(STAGE, fg))

    for v in VIDEOS:
        vdir = os.path.join(OUT, v)
        if not os.path.isdir(vdir):
            continue
        dst = os.path.join(STAGE, "annotations", v)
        os.makedirs(dst, exist_ok=True)
        import glob
        expected = {os.path.basename(s) for s in glob.glob(os.path.join(vdir, "*"))}
        for f in os.listdir(dst):
            if os.path.isfile(os.path.join(dst, f)) and f not in expected:
                os.remove(os.path.join(dst, f))
        for s in glob.glob(os.path.join(vdir, "*")):
            f = os.path.basename(s)
            if f.endswith((".json", ".csv", ".npz", ".png")):
                shutil.copy2(s, os.path.join(dst, f))
        for md in ("meshes", "mano_meshes"):
            if os.path.isdir(os.path.join(vdir, md)):
                shutil.copytree(os.path.join(vdir, md),
                                os.path.join(dst, md), dirs_exist_ok=True)
        for s in sorted(glob.glob(os.path.join(vdir, "*.mp4"))):
            f = os.path.basename(s)
            print(f"[{v}] transcode {f} ({human(os.path.getsize(s))}) ...")
            transcode(s, os.path.join(dst, f))

    sc = os.path.join(REPORT, "assets", "long1_screencast.mp4")
    if os.path.exists(sc):
        shutil.copy2(sc, os.path.join(STAGE, "long1_run_screencast.mp4"))

    with open(os.path.join(STAGE, "README.txt"), "w", encoding="utf-8") as f:
        f.write(_readme())

    zip_path = os.path.join(HERE, "dist", "ZhuKeyu.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(STAGE):
            for fn in files:
                fp = os.path.join(root, fn)
                z.write(fp, os.path.relpath(fp, os.path.dirname(STAGE)))
    print(f"\nwrote {zip_path} ({human(os.path.getsize(zip_path))})")

def _readme():
    return (
        "EgoHand 提交包 / Submission package — Zhu Keyu\n"
        "代码仓库: https://github.com/KeyuZHU19/EgoData\n\n"
        "目录结构:\n"
        "  ZhuKeyu.pdf            中文报告（论文格式）\n"
        "  pipeline_main.png      总体框架图（报告图 1）\n"
        "  long1_run_screencast.mp4   long1 标注脚本运行录屏（log + 部分结果）\n"
        "  annotations/<video>/   每个样例视频的自动标注结果与可视化:\n"
        "      annotation.json    层级切分 + 多粒度描述 + 几何引用 (+ 重定向指标)\n"
        "      trajectory.csv     手腕 2D/3D 轨迹、6-DoF 朝向、抓握信号\n"
        "      signals.npz        每帧操作状态信号\n"
        "      viz_timeline.png   层级切分时间线\n"
        "      viz_trajectory.png 2D/3D 轨迹图\n"
        "      viz_overlay.mp4    叠加可视化视频（关键点/状态/片段）\n"
        "      valid_clips.mp4    由有效片段拼接的新视频\n"
        "      retarget_franka.mp4 / viz_retarget.png  机械臂运动视频与对比 (仅 short1/short2)\n"
        "\n视频均已用 H.264 压缩以便查看；原始无压缩输出可由仓库脚本重新生成。\n"
    )

if __name__ == "__main__":
    build()
