# Running Jarvis on the Jetson Nano

The same code runs on the laptop and on the Jetson. On a Jetson, Jarvis switches to the
**Jetson profile** automatically (or force it with `--jetson`):

| | Laptop | Jetson |
|---|---|---|
| YOLO | `.pt` files | TensorRT `.engine` files when present (much faster) |
| Depth / stairs / free space | every 2nd frame | every 4th frame, and only if the depth library is installed |
| Speech | Whisper + Vosk | Vosk only: fixed commands + free speech for Gemini questions |
| Gemini | `google-genai` package | direct HTTPS call (Python 3.8 cannot install `google-genai`) |

Change Jetson values in `config.json` under `"jetson"` (`yolo_imgsz`, `depth_enabled`,
`depth_every_n_frames`, `whisper_enabled`, `prefer_tensorrt`). The startup log shows the profile:
`[Device] Profile: jetson | YOLO 416px TensorRT | depth every 4 frames | speech: Vosk only | CUDA: True`

## 1. Get into the container

```
sudo docker start -ai jarvis
cd /jarvis
```
(`~/jarvis` on the Jetson is the same folder as `/jarvis` inside the container.)

## 2. Update the code

On the Jetson **outside** the container (normal terminal):
```
cd ~/jarvis
git pull origin phone-nav
```

## 3. Copy the files that are not on GitHub (from the laptop)

In **PowerShell on the laptop**, Jetson on the same Wi-Fi or USB (`192.168.55.1` over USB;
otherwise use the Jetson's Wi-Fi IP from `hostname -I`):
```
cd "C:\Users\Mithun T P\Desktop\New folder\jarvis\Jarvis"
scp yolov8n.pt .env vikas@192.168.55.1:~/jarvis/
ssh vikas@192.168.55.1 "mkdir -p ~/jarvis/runs/detect/train-6/weights"
scp runs\detect\train-6\weights\best.pt vikas@192.168.55.1:~/jarvis/runs/detect/train-6/weights/
scp -r tts_cache vikas@192.168.55.1:~/jarvis/
scp -r routes vikas@192.168.55.1:~/jarvis/
```
The Vosk model downloads by itself on first start (needs internet). `tts_cache` is optional:
without it Jarvis creates the voice files on first start with internet (slower first start).

## 4. Optional extras (inside the container)

```
pip install "osmnx==1.9.4"          # campus navigation (map routing + recorded routes)
pip install "transformers==4.46.3"  # depth / stairs / free space
```
If one fails to install, Jarvis still runs - that feature just stays off. Send the error.

## 5. Make YOLO fast (once, inside the container)

```
cd /jarvis
python3 tools/export_tensorrt.py
```
Takes several minutes per model. It creates `yolov8n.engine` and `best.engine`; Jarvis uses them
automatically. Re-run it if you change `yolo_imgsz`.

## 6. Camera, GPS, sound

- **Camera:** phone and Jetson on the same Wi-Fi/hotspot. Put the IP Webcam address in
  `config.json` -> `camera_url` (e.g. `http://192.168.43.1:8080/video`).
- **GPS over USB:** on the Jetson host (outside the container): `sudo apt install -y adb`, plug
  the phone in, then keep this running in a second terminal:
  `while true; do adb reverse tcp:8081 tcp:8081; sleep 5; done`
  Traccar URL stays `http://127.0.0.1:8081`.
  **GPS over Wi-Fi instead:** Traccar URL `http://<jetson-wifi-ip>:8081`.
- **Microphone = the phone (no USB mic needed):** in IP Webcam turn on audio
  (Settings -> Audio mode -> Enabled), then start Jarvis with `--mic phone`. Jarvis listens to
  the phone's mic over Wi-Fi (`http://PHONE-IP:8080/audio.wav`). Test that URL in a browser first.
- **Sound:** plug a USB headset into the Jetson. Check inside the container with `arecord -l` and
  `aplay -l`. Pick the mic with `--mic <number or name>`.

## 7. Start Jarvis (inside the container)

```
cd /jarvis
python3 assistant.py --no-show
```
`--no-show` because the container has no window access. On the Jetson Jarvis starts in **vision mode** (obstacle alerts + Gemini; navigation still works when you say "take me to ..."). Add `--nav-only` for navigation-only mode.

## Power

"System throttled due to Overcurrent" means too little power. Use a **5V 4A barrel-jack
adapter with the jumper on J48**, and `sudo nvpmodel -m 0 && sudo jetson_clocks` on the host.

## USB GPS module (NEO-6M / NEO-M8N / VK-172)

A GPS module plugged into the Jetson gives a fresh fix every second, so there are no old or missing
fixes from the phone. Jarvis uses the module whenever it has a fix and falls back to the phone GPS
(Traccar) automatically. Accuracy is about the same as the phone (3-5 m in open sky, worse near
tall buildings) - keep the antenna facing the sky.

**Wiring (NEO-6M through a CP2102 USB-serial adapter, 4 female-female jumpers):**

| NEO-6M | CP2102 |
|--------|--------|
| VCC    | 5V     |
| GND    | GND    |
| TX     | RXD    |
| RX     | TXD    |

**Or wire the NEO-6M straight to the Jetson's 40-pin header (no adapter):** VCC -> pin 2 (5V),
GND -> pin 6, module TX -> pin 10, module RX -> pin 8. It shows up as `/dev/ttyTHS1`. Free the port
once on the host: `sudo systemctl stop nvgetty && sudo systemctl disable nvgetty`.

A ready USB stick (VK-172) needs no wiring. The first fix after power-on can take 1-5 minutes
outdoors; the module's LED blinks once a second when it has a fix.

**1. On the Jetson (host, not the container) check that it shows up:**

```bash
ls /dev/ttyUSB* /dev/ttyACM*        # CP2102 -> /dev/ttyUSB0, VK-172 -> /dev/ttyACM0
sudo cat /dev/ttyUSB0               # lines starting with $GPGGA / $GPRMC = working (Ctrl+C)
```

If `/dev/ttyUSB0` appears and then disappears, remove `brltty`: `sudo apt remove brltty`.

**2. Give the container access to USB devices (once).** Save the current container, then make a
new one with `--privileged -v /dev:/dev`:

```bash
sudo docker commit jarvis jarvis-image
sudo docker rm -f jarvis
sudo docker run -it --name jarvis --runtime nvidia --network host --privileged \
  -v /dev:/dev -v /home/vikas/jarvis:/jarvis \
  -v /run/user/1000/pulse:/run/user/1000/pulse \
  -v /home/vikas/.config/pulse/cookie:/root/.config/pulse/cookie:ro \
  -e PULSE_SERVER=unix:/run/user/1000/pulse/native \
  jarvis-image bash
```

Next time just use `sudo docker start -ai jarvis`.

**3. Test it inside the container:**

```bash
cd /jarvis
python3 gps_serial.py               # finds the port + speed by itself; prints each fix
python3 gps_serial.py /dev/ttyUSB0 9600    # if auto-detect fails
```

**4. Run Jarvis as usual.** The module is found automatically (`--gps-port auto`). Use
`--gps-port off` to use only the phone, or `--gps-port /dev/ttyUSB0` to name the port.
`tools/record_route.py` uses the module too.

## Update the campus map from the internet

Routing works offline on the campus `.osm` file. To get paths you or others added on
openstreetmap.org, run this with internet (phone hotspot data):

```bash
python3 tools/refresh_campus_map.py                       # active campus
python3 tools/refresh_campus_map.py --campus college
python3 tools/refresh_campus_map.py --dry-run             # download and check only
```

It downloads the same area, checks it has walkable paths, keeps the old file as
`siddaganga.osm.bak-<date>`, installs the new one and rebuilds the graph. Restart Jarvis afterwards.
To undo, copy the `.bak` file back over `siddaganga.osm`.
