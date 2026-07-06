# EgoHand — 第一视角操作视频自动标注

以“手部操作状态”为主干信号，对第一视角操作视频做多层级时序切分、多粒度语言描述与
手部几何提取，并可将手部轨迹重定向到 Franka 机械臂。

## 安装

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_models.sh          # 下载 MediaPipe 手部模型
```

语言描述用到视觉语言模型（可选）：

```bash
pip install "transformers>=4.49" accelerate qwen-vl-utils torch torchvision
```

## 运行

```bash
python run.py --video path/to/video.mp4 --out outputs
```

输出 `outputs/<name>/`：

- `annotation.json` — 时序切分 + 多粒度描述 + 几何轨迹引用
- `trajectory.csv` — 手腕 2D/3D 轨迹、6-DoF 朝向、抓握信号
- `viz_timeline.png` / `viz_overlay.mp4` / `viz_trajectory.png` — 可视化
- `valid_clips.mp4` — 有效片段合集

可选开关：

- `--retarget` — short 视频：MuJoCo 中 Franka 轨迹重定向
- `--mesh` — 导出手部网格
- `--no-caption` — 跳过视觉语言模型，仅用运动学模板描述

## 报告

中文报告见 `report/report.tex`（XeLaTeX，或运行 `bash report/build.sh`）。
