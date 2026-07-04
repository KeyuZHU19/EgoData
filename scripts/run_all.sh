#!/usr/bin/env bash
# Run the full annotation pipeline on every sample video.
# short1/short2 additionally run the MuJoCo Franka retargeting.
set -uo pipefail
cd "$(dirname "$0")/.."
source ../.venv/bin/activate 2>/dev/null || source .venv/bin/activate
export MUJOCO_GL=egl
DATA=${DATA:-../egodata}
OUT=${OUT:-outputs}

for v in short1 short2; do
  echo "############ $v ############"
  python run.py --video "$DATA/$v.mp4" --out "$OUT" --retarget
done
for v in long1 long2 long3; do
  echo "############ $v ############"
  python run.py --video "$DATA/$v.mp4" --out "$OUT"
done
echo "ALL_DONE"
