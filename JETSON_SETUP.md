# Jetson Orin Nano Setup Guide

Step-by-step from an unboxed Jetson Orin Nano Developer Kit to the person
counter running at 30 FPS with a TensorRT engine, reachable from any
browser in the office. General project usage lives in [README.md](README.md).

## 1. What you need

- Jetson Orin Nano Developer Kit + its power supply
- microSD card, 64 GB+ (or an NVMe SSD — faster, recommended if you have one)
- Logitech USB camera (StreamCam or similar UVC cam)
- Ethernet or Wi-Fi on the same network as your office machines
- Monitor + keyboard for first boot (afterwards SSH is enough)

## 2. Flash JetPack 6.x

1. Download the **JetPack 6.x SD card image** for the Orin Nano Developer
   Kit from <https://developer.nvidia.com/embedded/jetpack> and write it
   to the microSD with [Balena Etcher](https://etcher.balena.io/)
   (or use **NVIDIA SDK Manager** on an Ubuntu host to flash NVMe).
2. Prefer **JetPack 6.2 or newer** — it ships the "Super" firmware that
   raises the Orin Nano's power ceiling to 25 W / 67 TOPS for free.
   Kits that shipped with older firmware get updated during the first
   boots; let the board finish its firmware update prompts.
3. First boot: accept the license, create a user, connect to the network.
4. Enable remote access, then the monitor can go:

   ```bash
   sudo apt update && sudo apt install -y openssh-server v4l-utils
   hostname -I    # note the IP, then: ssh <user>@<that-ip> from your PC
   ```

Check what you ended up with at any time:

```bash
cat /etc/nv_tegra_release   # L4T / JetPack version
sudo nvpmodel -q            # active power mode (look for MAXN SUPER)
```

## 3. Copy the project onto the Jetson

From the dev PC (WSL2), either push the repo somewhere and clone it, or
rsync it straight over:

```bash
rsync -av --exclude .venv --exclude .git --exclude '*.engine' \
    ~/Project/nv-jetson-cv/ <user>@<jetson-ip>:~/nv-jetson-cv/
```

`.engine` files are excluded on purpose — TensorRT engines only run on
the machine (and JetPack version) that built them, so the Jetson builds
its own in step 6.

## 4. Python environment

JetPack already provides CUDA, cuDNN, and TensorRT system-wide. Create
the venv **with `--system-site-packages`** so the TensorRT Python
bindings stay visible inside it — the export in step 6 needs them:

```bash
cd ~/nv-jetson-cv
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
```

Install PyTorch **before** the requirements. The plain PyPI wheel is
CPU-only on Jetson; you need NVIDIA's CUDA build matching your JetPack.
Follow the copy-paste block for your JetPack version in the
[Ultralytics Jetson guide](https://docs.ultralytics.com/guides/nvidia-jetson/)
(or grab the wheels from
<https://developer.nvidia.com/embedded/downloads>), then:

```bash
pip install -r requirements.txt
```

Verify the GPU is actually in play before going further:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
# expect something like: 2.x.x  True   — if False, the wheel is CPU-only
```

## 5. Camera check and first run

```bash
./scripts/check_camera.sh
```

The Logitech cam should appear as `/dev/video0` and list
`MJPG 1280x720 @ 30 fps` among its formats (the app forces MJPG —
uncompressed YUYV caps out around 5 FPS at 720p).

`config.yaml` already defaults to `source: 0`, so:

```bash
python -m src.app --headless
```

First run downloads the YOLOv8n weights (~6 MB). Open
`http://<jetson-ip>:8080` from any machine in the office: live video,
boxes, track IDs, the yellow counting line, and in/out/occupancy stats.
Expect roughly **15–20 FPS** at this stage — the `.pt` path is the slow
one; fix that next.

## 6. TensorRT engine (the big speedup)

One-time export, takes several minutes on the Orin:

```bash
./scripts/export_tensorrt.sh yolov8n.pt
```

Then point the config at the result — change one line in `config.yaml`:

```yaml
model: yolov8n.engine
```

Run again and the model side jumps to **60+ FPS**; end-to-end you'll sit
at the camera's 30 FPS with plenty of headroom. Re-run the export after
any JetPack upgrade — an engine built on one TensorRT version won't load
on another.

## 7. Max out the hardware

```bash
sudo nvpmodel -m 0      # highest power mode (MAXN / MAXN SUPER)
sudo jetson_clocks      # pin clocks to max (resets on reboot)
```

`nvpmodel` may ask to reboot. On JetPack 6.2+ confirm `sudo nvpmodel -q`
reports **MAXN SUPER**; on older firmware, upgrade to unlock it. To make
`jetson_clocks` stick across reboots, add it to a boot service or crontab
(`@reboot /usr/bin/jetson_clocks`).

## 8. Run on boot (optional)

Make it a service so the counter survives reboots and runs unattended:

```bash
sudo tee /etc/systemd/system/person-counter.service > /dev/null <<EOF
[Unit]
Description=Office person counter
After=network-online.target

[Service]
User=$USER
WorkingDirectory=$HOME/nv-jetson-cv
ExecStart=$HOME/nv-jetson-cv/.venv/bin/python -m src.app --headless
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now person-counter
journalctl -u person-counter -f    # watch the logs
```

The dashboard at `http://<jetson-ip>:8080` is now always on.

## 9. Placing the counting line

With the dashboard open, watch where people actually pass through the
doorway and edit `line:` in `config.yaml` (normalized `[[x1,y1],[x2,y2]]`
coordinates) so the line cuts **across** their path — people must cross
it, not walk parallel to it. Crossings are detected at the bottom-center
of each person's box, roughly their feet. If in/out are reversed for
your camera angle, set `swap_direction: true`. Restart the app (or
`sudo systemctl restart person-counter`) after edits.

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `torch.cuda.is_available()` is `False` | CPU-only PyPI wheel installed — reinstall NVIDIA's Jetson wheel (step 4) |
| Export fails with `No module named 'tensorrt'` | venv created without `--system-site-packages` — recreate it (step 4) |
| Engine fails to load / deserialize error | Engine built on a different TensorRT/JetPack — re-run `./scripts/export_tensorrt.sh` |
| Camera stuck at ~5 FPS | Cam is on a USB 2.0 hub or MJPG missing from `check_camera.sh` output — plug directly into the Jetson's USB 3 port |
| `/dev/video0` missing | `sudo apt install v4l-utils`, replug the camera, check `dmesg | tail` |
| Dashboard unreachable from other machines | Jetson firewall (`sudo ufw allow 8080`) or wrong IP — verify with `hostname -I` |
| FPS lower than expected | `sudo nvpmodel -m 0 && sudo jetson_clocks`; confirm `model:` points at the `.engine`, not `.pt` |
