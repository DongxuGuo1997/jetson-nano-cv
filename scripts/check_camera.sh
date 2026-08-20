#!/usr/bin/env bash
# Probe the USB camera: list devices and the formats/resolutions/FPS it supports.
# Usage: ./scripts/check_camera.sh [/dev/video0]
set -e

if ! command -v v4l2-ctl >/dev/null; then
    echo "v4l2-ctl not found — install with: sudo apt install v4l-utils" >&2
    exit 1
fi

v4l2-ctl --list-devices

DEV="${1:-/dev/video0}"
echo
echo "=== Formats supported by $DEV ==="
v4l2-ctl -d "$DEV" --list-formats-ext
