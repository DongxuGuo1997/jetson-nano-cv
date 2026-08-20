#!/usr/bin/env bash
# Run from WSL2: push the Windows-attached webcam into WSL as an MJPEG
# network stream. Needed because usbipd-win cannot forward webcam video
# (isochronous USB transfers fail with urb->status -104).
#
# Start the counter first, listening for the stream:
#   python -m src.app --source "tcp://0.0.0.0:8090?listen=1"
# then run this script in a second terminal:
#   ./scripts/stream_from_windows.sh ["Logitech StreamCam"] [8090]
set -e

CAM="${1:-Logitech StreamCam}"
PORT="${2:-8090}"
WSL_IP=$(hostname -I | awk '{print $1}')

FF=$(find /mnt/c/Users/*/AppData/Local/Microsoft/WinGet/Packages \
        -maxdepth 5 -name ffmpeg.exe 2>/dev/null | head -1)
[ -z "$FF" ] && FF=$(command -v ffmpeg.exe || true)
if [ -z "$FF" ]; then
    echo "ffmpeg.exe not found on Windows — install with: winget install Gyan.FFmpeg" >&2
    exit 1
fi

echo "Streaming '$CAM' -> tcp://$WSL_IP:$PORT  (Ctrl-C to stop)"
exec "$FF" -hide_banner -loglevel warning \
    -f dshow -rtbufsize 100M -vcodec mjpeg -video_size 1280x720 -framerate 30 \
    -i video="$CAM" -c:v copy -flush_packets 1 -f mjpeg \
    "tcp://$WSL_IP:$PORT?tcp_nodelay=1"
