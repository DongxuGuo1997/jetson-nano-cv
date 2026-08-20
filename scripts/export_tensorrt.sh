#!/usr/bin/env bash
# Run ON THE JETSON: export YOLOv8n to a TensorRT engine (~3-4x faster than .pt).
# FP16 roughly halves latency on the Orin with no visible accuracy loss here.
# The export takes several minutes; the .engine only works on the machine
# (and JetPack version) that built it.
# Usage: ./scripts/export_tensorrt.sh [yolov8n.pt]
set -e

MODEL="${1:-yolov8n.pt}"
yolo export model="$MODEL" format=engine half=True device=0
echo
echo "Done. Point 'model:' in config.yaml at the generated .engine file."
