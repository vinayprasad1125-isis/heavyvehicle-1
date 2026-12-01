# Heavy Vehicle Blind Spot Detection - Phase 1

This prototype displays responsive ESP32-CAM footage with a manually
calibrated virtual blind-spot polygon and an optional lightweight ground-region
estimator. It does not perform vehicle detection, automatic road/floor
understanding, physical distance estimation, ultrasonic sensing, alerts, or
ESP32 control.

## Automatic ground mode

Automatic mode is enabled by default. It processes a resized copy of each
newest frame and:

1. Restricts search to the saved four-point side-camera ground ROI.
2. Uses Lab color distance from the ROI's robust median, plus HSV brightness
   and saturation guards.
3. Applies morphological opening/closing and connected-component filtering.
4. Estimates a simple quadrilateral from stable mask extents rather than
   tracing every contour.
5. Smooths the quadrilateral over time and reports confidence.

The green overlay is the actual estimated mask. The red polygon is generated
from that mask only while the status says `AUTO GROUND`. `LOW CONFIDENCE` keeps
the last stable estimate briefly; repeated failures switch to `MANUAL`.
This is an explainable image heuristic, not proof that pixels are road or
floor. Shadows, wet pavement, truck bodywork, nearby objects, and changing
illumination can make the estimate unreliable.

The detector settings are stored in [ground_config.json](ground_config.json).
The ROI is separate from the segmentation mask: it only limits where the
detector may search.

## Camera endpoint and lag handling

The application verifies `http://10.28.135.120:81/stream` before using it.
Currently that endpoint does not return a usable MJPEG response. The camera's
`http://10.28.135.120/capture` endpoint returns valid 320x240 JPEG frames, so the
application automatically uses it as a live-frame fallback.

Capture runs in a background thread that retains only the newest frame. Slow
network requests therefore do not block the OpenCV display or cause old frames
to build up in a queue. The application reports the approximate display FPS
in the video window and retries the stream endpoint every 30 seconds without
repeatedly printing failure messages.

Only one application instance, capture worker, `VideoCapture`, and display
window are allowed. A second launch exits with a clear message. The window
diagnostics separately report capture, processing, and display FPS, processing
time, and frame age.

If an older copy is already running, list only this application before
stopping it:

```bash
pgrep -af 'python(3)? .*blind_spot_overlay.py'
kill <PID>
```

Replace `<PID>` with the specific process ID printed by `pgrep`. Do not use
`killall` or terminate unrelated Python processes.

## Optional XCLK setting

The camera settings page defines and uses this endpoint:

```text
GET http://10.28.135.120/xclk?xclk=<MHz>
```

The application does not change XCLK by default. To request the same setting
shown in the camera interface, run:

```bash
python blind_spot_overlay.py --xclk 17
```

The request is sent before the capture reader connects. A successful HTTP 200
response means the firmware accepted the request; the endpoint does not return
a value for independent readback. The settings page applies this request while
the camera is running, but the exact supported range is firmware-specific.
Use a value already accepted by the camera UI. The Python application does not
flash firmware or change XCLK unless `--xclk` is explicitly supplied.

## Installation on macOS

```bash
cd ~/development/heavyvehicle
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `opencv-python` package provides Intel and Apple Silicon macOS wheels, so
no separate OpenCV installation is required.

## Run

```bash
cd ~/development/heavyvehicle
source .venv/bin/activate
python blind_spot_overlay.py
```

Press **Q** or **Escape** to exit. The displayed FPS is the application
display rate, not a claim about the camera capture rate.

Controls during live display:

- **G**: select and save a four-point ground/road ROI, then learn its Lab color.
- **A**: toggle `AUTO GROUND` and `MANUAL`.
- **M**: toggle the green ground-mask visualization.
- **C**: recalibrate the manual four-point blind-spot polygon.
- **R**: reset manual and ground calibration to defaults.

## Calibrate the boundary

Start calibration on a frozen camera frame:

```bash
python blind_spot_overlay.py --calibrate
```

You can also press **C** while the live display is running. Click four points
in this order:

1. far-left
2. far-right
3. near-right
4. near-left

After all four points are selected, press **Enter** or **Y** to save, **R** to
redo, or **Q/Escape** to cancel. The selection is saved as normalized
coordinates in `calibration.json`, so it remains anchored to the camera image
when the resolution changes.

The polygon is a manually selected image-space region. It does not
automatically identify the road or floor and does not represent a physical
distance such as 400 cm without separate ground-plane calibration.

Reset the saved calibration:

```bash
python blind_spot_overlay.py --reset-calibration
```

You can also press **R** during live display to reset to the built-in
perspective-shaped default. If the camera moves, press **C** and recalibrate.

## Ground calibration

Use a frozen frame to select a quadrilateral that contains visible road or
ground in the adjacent lane:

```bash
python blind_spot_overlay.py --ground-calibrate
```

Click `far-left`, `far-right`, `near-right`, and `near-left` around a region
that is genuinely ground. Press **Enter** or **Y** to save, **R** to redo, or
**Q/Escape** to cancel. The application learns a robust Lab reference from
that ROI and writes it to `ground_config.json`. It does not automatically
discover the road outside the selected ROI.

For both manual boundary and ground ROI calibration:

```bash
python blind_spot_overlay.py --calibrate --ground-calibrate
```

The command-line `--manual` option disables automatic ground detection for one
run:

```bash
python blind_spot_overlay.py --manual
```

The red zone is not a physical 400 cm boundary. A ground mask and image-space
perspective quadrilateral cannot establish real-world distance without
ground-plane calibration. This remains a research prototype, not a certified
vehicle safety system.

## Standalone pretrained segmentation experiment

The live application is intentionally unchanged. The separate experiment uses
`nvidia/segformer-b0-finetuned-ade-512-512`, a pretrained 150-class ADE20K
semantic-segmentation checkpoint. Its label map includes `road`, `floor`,
`sidewalk`, `earth`, `field`, `sand`, `land`, and `dirt track`, as well as
vehicle classes such as `car`, `truck`, and `bus`.

The `road` class is not a universal ground class: it does not automatically
include indoor floors or every ground material. The model must be evaluated on
side-mounted camera images before any runtime use is considered.

The experiment has its own dependency file and virtual environment:

```bash
cd ~/development/heavyvehicle
python3 -m venv .venv-ml
source .venv-ml/bin/activate
python -m pip install -r requirements-ml.txt
```

Create a local synthetic smoke-test image without accessing the camera:

```bash
python test_pretrained_segmentation.py \
  --create-test-image artifacts/test_scene.png
```

Run segmentation on that local image:

```bash
python test_pretrained_segmentation.py \
  artifacts/test_scene.png \
  --device auto \
  --output artifacts/pretrained_segmentation.png
```

The output contains three panels:

1. Original image.
2. Predicted class-color mask.
3. Blended segmentation overlay.

The script prints all 150 available labels and highlights surface-related
classes. It does not connect to the ESP32-CAM, modify the live application,
train a model, or claim that the pretrained predictions are suitable for a
vehicle safety boundary.

## Virtual ground-boundary viewer

The separate [virtual_ground_boundary.py](virtual_ground_boundary.py) viewer
uses the ESP32-CAM stream or snapshot fallback and the ML environment. It does not
import or modify `blind_spot_overlay.py`. Image-space boundary mode is the
default and loads normalized corners from `virtual_boundary_points.json`:

1. top-left `(0.30, 0.50)`
2. top-right `(0.70, 0.50)`
3. bottom-right `(0.95, 0.98)`
4. bottom-left `(0.05, 0.98)`

The points are scaled to each incoming frame, so the boundary survives camera
resolution changes. Optional metric calibration remains available for
experiments, but is not required for the red danger zone.

Its default dimensions are estimates:
2.5 m width, 4.0 m forward distance, and 1.0 m depth. They are not measured
until a ground-plane calibration is saved.

Install and launch it with:

```bash
cd ~/development/heavyvehicle
source .venv-ml/bin/activate
python virtual_ground_boundary.py
```

The viewer uses one camera worker, one latest-frame buffer, one inference
worker, and one Tk window. It shows the optional SegFormer ground mask and the
image-space red trapezoid.
The viewer keeps only the newest captured frame, performs inference outside the
Tk event loop, and reports measured capture FPS, display FPS, inference FPS,
average inference time, and current frame age in the status line. For a
smoother preview, the ground-mask diagnostic is disabled by default; it remains
available through the **Show ground mask** checkbox. SegFormer
inference is throttled by `inference_interval_s` in
`virtual_boundary_config.json` (the default is 0.2 seconds, or up to 5
inferences per second when the hardware can sustain it). The viewer selects
MPS on Apple Silicon when available and falls back to CPU if an MPS inference
fails.

### Metric calibration

Click **Calibrate Ground Plane**, then click four visible, coplanar points in
this order:

1. near-left
2. near-right
3. far-right
4. far-left

Enter the measured ground coordinates for those same points in metres. Use
`+Y` forward from the vehicle and `+X` toward camera-right. The four image
points and four measured ground points must correspond exactly and must not be
collinear. The mapping is saved separately in
`virtual_boundary_calibration.json`; it never overwrites `calibration.json`.

The mapping is a planar homography. It establishes metric scale only to the
extent that the four supplied measurements are accurate and the visible
surface is planar. No camera height, focal length, pitch, or 400 cm distance
is invented by the application. Lens distortion is not separately calibrated.

The width, forward distance, and depth fields are ground-plane metres. Changing
them changes the projected rectangle in ground coordinates, not arbitrary
screen coordinates. Reset Calibration removes only the optional metric mapping;
it does not disable the image-space boundary.

### Editing the image-space boundary

Click **Modify Boundary**, then drag any of the four numbered handles directly
on the camera image. The canvas-to-frame conversion accounts for letterboxing.
Points are clamped to the frame, and a move is accepted only when the polygon
remains a simple, non-self-intersecting quadrilateral.

- **Save Boundary** writes normalized points to `virtual_boundary_points.json`.
- **Cancel** restores the last saved geometry.
- **Reset to Default** restores the four documented default points.

Intrusion decisions are forced clear while editing and resume after Save or
Cancel.

The SegFormer output also provides ADE20K object classes configured in
`virtual_boundary_config.json` (such as `person`, `car`, `truck`, and `bus`).
For each present class, the viewer records an image-space bounding box and
uses its object-segmentation pixels to test overlap with the current red
boundary. Any overlap sets the camera zone to `ZONE_OCCUPIED`; otherwise it
is `ZONE_CLEAR`. Two consecutive inference results are required by default to change state. The
`zone_min_overlap_pixels` setting rejects tiny isolated overlaps.

The viewer sends plain-text `POST` messages to the configured
`sensor_zone_url` (currently the sensor ESP32 at `192.168.1.10`):
`ZONE_OCCUPIED` or `ZONE_CLEAR`. A background sender uses a 250 ms request
timeout and sends heartbeats every 0.75 seconds, so network failures do not
freeze the camera window. The firmware expires the camera alert after 2
seconds without a valid message. This camera state is independent of the
ultrasonic state; the buzzer is active when either state is active.

The SegFormer ground mask remains diagnostic only. ADE20K `road` does not mean
every type of ground, and segmentation does not move or reshape the calibrated
rectangle. This object-zone result is a prototype detector and does not
validate physical safety distance.
