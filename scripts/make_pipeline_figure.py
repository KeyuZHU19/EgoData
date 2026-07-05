#!/usr/bin/env python3
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib import font_manager

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "report")
os.makedirs(OUT, exist_ok=True)

CJK = None
for cand in ["Noto Sans CJK SC", "Noto Serif CJK SC", "AR PL UMing CN", "AR PL UKai CN"]:
    try:
        font_manager.findfont(cand, fallback_to_default=False)
        CJK = cand
        break
    except Exception:
        continue
if CJK:
    plt.rcParams["font.sans-serif"] = [CJK]
    plt.rcParams["axes.unicode_minus"] = False

C = {
    "in": "#dfe7f5", "back": "#ffe3b3", "seg": "#cdeccd", "cap": "#d9d2f0",
    "geo": "#cfe9f2", "rt": "#f6d0d0", "out": "#e8e8e8",
}
EDGE = "#444444"

def box(ax, x, y, w, h, text, color, fontsize=11, bold=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                       linewidth=1.6, edgecolor=EDGE, facecolor=color)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=("bold" if bold else "normal"), wrap=True)
    return (x + w / 2, y, x + w / 2, y + h)  # cx, ybot, cx, ytop

def arrow(ax, p0, p1, color=EDGE, style="-|>", lw=1.8, rad=0.0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=16,
                        lw=lw, color=color, connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)

def draw(zh=True, sketch=False):
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_xlim(0, 13); ax.set_ylim(0, 9); ax.axis("off")

    T = (lambda a, b: a) if zh else (lambda a, b: b)

    title = T("EgoHand：以“手部操作状态”为主干的第一视角视频标注管线",
              "EgoHand: a hand-state-centric egocentric annotation pipeline")
    ax.text(6.5, 8.7, title, ha="center", va="center", fontsize=15, fontweight="bold")

    box(ax, 5.0, 7.6, 3.0, 0.7,
        T("输入：第一视角操作视频", "Input: egocentric manipulation video"),
        C["in"], 12, True)

    box(ax, 2.3, 6.2, 8.4, 0.95,
        T("① 手部追踪 + 操作状态主干信号\n"
          "MediaPipe 21关键点 · 手腕位姿/速度 · 抓握开合 · 手部尺度(深度) · 运动能量",
          "Hand tracking + manipulation-state backbone\n"
          "21 landmarks · wrist pose/vel · grasp aperture · scale(depth) · motion"),
        C["back"], 11, True)

    y = 4.2
    box(ax, 0.3, y, 2.9, 1.5,
        T("② 多层级时序切分\n场景 → 子任务 → 动作基元\n(reach/grasp/transport/\nmanipulate/release)\n+ 有效片段过滤",
          "Hierarchical segmentation\nscene→activity→primitive\n+ validity filter"),
        C["seg"], 10)
    box(ax, 3.4, y, 2.9, 1.5,
        T("③ 多粒度语言描述\nVLM语义(场景/任务/\n物体/交互)\n+ 运动学接地字段",
          "Multi-granularity captions\nVLM semantics + kinematic grounding"),
        C["cap"], 10)
    box(ax, 6.5, y, 2.9, 1.5,
        T("④ 手部几何\n姿态 · 2D/3D轨迹\n6-DoF朝向\nmesh(可选)",
          "Hand geometry\npose · 2D/3D trajectory\n6-DoF · mesh(opt)"),
        C["geo"], 10)
    box(ax, 9.6, y, 3.1, 1.5,
        T("⑤ 机械臂重定向\nMuJoCo Franka\n微分IK + 抓握→夹爪\n[仅 short1/short2]",
          "Robot retarget\nMuJoCo Franka\ndiff-IK + grasp→gripper\n[short1/short2]"),
        C["rt"], 10)

    box(ax, 1.5, 1.6, 10.0, 1.0,
        T("输出：annotation.json（层级切分+多粒度描述+几何引用） · 叠加可视化视频 · "
          "时间线图 · 2D/3D轨迹 · 有效片段合集视频 · 机械臂运动视频",
          "Outputs: annotation.json · overlay video · timeline · trajectory · "
          "valid-clip video · robot video"),
        C["out"], 10, True)

    arrow(ax, (6.5, 7.6), (6.5, 7.15))                 # input -> backbone
    for bx in (1.75, 4.85, 7.95, 11.15):
        arrow(ax, (bx if bx < 6 else bx, 6.2), (bx, y + 1.5), rad=0.0)
    for bx in (1.75, 4.85, 7.95, 11.15):
        arrow(ax, (bx, y), (6.5, 2.6), rad=0.0)        # branches -> output

    ax.text(11.9, 6.0,
            T("同一主干信号\n驱动所有下游任务", "one backbone\ndrives every task"),
            ha="right", va="center", fontsize=9, style="italic", color="#8a5a00")

    fig.tight_layout()
    name = "pipeline_sketch.png" if sketch else ("pipeline_zh.png" if zh else "pipeline_en.png")
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))

if __name__ == "__main__":
    draw(zh=True)
    try:
        with plt.xkcd():
            draw(zh=False, sketch=True)
    except Exception as e:
        print("sketch variant skipped:", e)
