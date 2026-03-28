# Buoy Tracker — YOLOv8s · ByteTrack · SAM2

Real-time buoy detection, tracking, and segmentation from a webcam or video source.

```
Frame  →  YOLOv8s detection  →  ByteTrack  →  SAM2 segmentation  →  overlay
```

---

## Files

| File | Purpose |
|------|---------|
| `run.py` | Entry point — opens camera, drives the loop |
| `tracker.py` | Core engine: detection + tracking + segmentation |
| `best.pt` | **Your** trained YOLOv8s model (place here) |
| `sam2_b.pt` | SAM2-Base weights (auto-downloaded on first run) |

---

## Setup

```bash
pip install -r requirements.txt
```

Place your `best.pt` in the same directory.

---

## Run

```bash
# Default webcam
python run.py

# Second USB camera
python run.py --source 1

# Video file
python run.py --source /path/to/video.mp4

# RTSP stream
python run.py --source rtsp://192.168.1.100:554/stream
```

### Keyboard shortcuts

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `S` | Save screenshot |
| `P` | Pause / resume |
| `T` | Toggle motion trails |

---

## Class mapping

Adjust `CLASS_META` in `tracker.py` if your label order differs:

```python
CLASS_META = {
    0: ("RED BUOY",       (  47,  59, 255)),  # #red_buoy
    1: ("GREEN BUOY",     (  59, 255,  59)),  # #green_buoy
    2: ("EAST CARDINAL",  (   0, 215, 255)),  # #east_cardinal  – gold
    3: ("WEST CARDINAL",  (   0, 140, 255)),  # #west_cardinal  – orange
    4: ("NORTH CARDINAL", ( 255, 191,   0)),  # #north_cardinal – sky blue
    5: ("SOUTH CARDINAL", ( 196,  77, 255)),  # #south_cardinal – magenta
}
```

Labels are drawn as `#east_cardinal · ID:3 · 0.87` at the bottom of each detection.

---

## How it works

1. **YOLOv8s** runs on each frame at the configured `CONF` / `IOU` thresholds.
2. **ByteTrack** (via `supervision`) assigns persistent track IDs and handles occlusions using a Kalman filter.  Since the buoy is "stable" and the camera moves, ByteTrack tracks pixel-space motion, so the buoy correctly appears to "move" in the frame.
3. **SAM2** receives the tracked bounding boxes as prompts and returns a precise segmentation mask per buoy.  The mask is overlaid with colour-coded transparency and a contour outline.
4. A **motion trail** (fading coloured line) shows the buoy's trajectory history over the last 45 frames.
5. A **velocity arrow** on each buoy points in the direction of recent movement.

---

## Performance tips

- Use `--fps-cap 15` on CPU to reduce load.
- Switch `DEVICE = "cuda"` in `tracker.py` if a GPU is available.
- For faster SAM2, replace `sam2_b.pt` with `sam2_t.pt` (tiny).
- Reduce `TRAIL_LEN` in `tracker.py` for less memory per track.