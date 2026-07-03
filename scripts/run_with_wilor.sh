#!/usr/bin/env bash
# End-to-end run WITH the WiLoR MANO 3D-hand backbone.
#   1) run the WiLoR preprocessor in the dedicated py3.10 env  -> outputs/<name>/wilor.npz
#   2) run the main annotation pipeline in the main env (auto-detects wilor.npz)
# Usage: scripts/run_with_wilor.sh ../egodata/short1.mp4 [--retarget]
set -uo pipefail
cd "$(dirname "$0")/.."
VIDEO="$1"; shift || true
EXTRA="$*"
ROOT="$(cd .. && pwd)"

echo "[1/2] WiLoR preprocess ($VIDEO) ..."
source "$ROOT/.venv-wilor/bin/activate"
python scripts/wilor_preprocess.py --video "$VIDEO" --out outputs --sample-fps 30 --mesh \
  2>&1 | grep -E "^\[wilor\]"
deactivate 2>/dev/null || true

echo "[2/2] main annotation pipeline ..."
source "$ROOT/.venv/bin/activate"
export MUJOCO_GL=egl
python run.py --video "$VIDEO" --out outputs $EXTRA
