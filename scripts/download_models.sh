#!/usr/bin/env bash
# Download the model weights required by the EgoHand pipeline.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

HAND_URL="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
if [ ! -f models/hand_landmarker.task ]; then
  echo "[download] MediaPipe HandLandmarker ..."
  curl -fSL -o models/hand_landmarker.task "$HAND_URL"
else
  echo "[skip] models/hand_landmarker.task already present"
fi
echo "[done] core models ready in ./models"
echo "VLM (Qwen2.5-VL) and HaMeR weights are fetched lazily on first use."
