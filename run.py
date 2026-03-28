"""
run.py
------
Launch the buoy tracker on a live webcam feed.

Usage:
    python run.py                    # auto-detect first available camera
    python run.py --source 0         # force camera index 0
    python run.py --source 1         # second camera
    python run.py --source video.mp4 # video file
    python run.py --source rtsp://…  # RTSP stream

Keys while running:
    Q / ESC  – quit
    S        – save screenshot  (screenshot_NNNN.jpg)
    P        – pause / resume
    T        – toggle trail display
"""

import argparse
import sys
import time

import cv2

from tracker import BuoyTracker


# ──────────────────────────────────────────────────────────────────────────────
#  Camera helpers
# ──────────────────────────────────────────────────────────────────────────────

# Ordered list of (backend_flag, backend_name) to try
_BACKENDS = [
    (cv2.CAP_ANY,         "AUTO"),
    (cv2.CAP_DSHOW,       "DirectShow"),       # Windows
    (cv2.CAP_MSMF,        "MediaFoundation"),  # Windows
    (cv2.CAP_AVFOUNDATION,"AVFoundation"),     # macOS
    (cv2.CAP_V4L2,        "V4L2"),             # Linux
    (cv2.CAP_GSTREAMER,   "GStreamer"),
    (cv2.CAP_FFMPEG,      "FFmpeg"),
]


def _try_open(source, backend_flag: int, backend_name: str):
    """Try opening *source* with one backend. Returns (cap, name) or (None, '')."""
    try:
        cap = cv2.VideoCapture(source, backend_flag)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, backend_name
            cap.release()
    except Exception:
        pass
    return None, ""


def open_camera(source_str: str):
    """
    Robustly open a camera / video source across Windows, macOS and Linux.

    Strategy
    --------
    1. If source is a video path or URL → open directly with AUTO/FFMPEG.
    2. If source is an integer index   → iterate backends until one works.
    3. If nothing works                → print OS-specific diagnostics and exit.
    """
    # ── video file / URL ──────────────────────────────────────────────────
    is_file_or_url = False
    try:
        int(source_str)
    except ValueError:
        is_file_or_url = True

    if is_file_or_url:
        cap = cv2.VideoCapture(source_str)
        if cap.isOpened():
            ok, f = cap.read()
            if ok and f is not None:
                print(f"[camera] Opened file/URL: {source_str}")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return cap
            cap.release()
        sys.exit(f"[ERROR] Cannot open file/URL: {source_str}")

    # ── integer camera index ──────────────────────────────────────────────
    cam_idx = int(source_str)
    print(f"[camera] Searching for camera index {cam_idx} …")
    for flag, name in _BACKENDS:
        cap, found = _try_open(cam_idx, flag, name)
        if cap:
            print(f"[camera] Opened camera {cam_idx} via {found}")
            return cap

    # ── nothing worked: OS-specific help ─────────────────────────────────
    print("\n[ERROR] Could not open any camera. Troubleshooting:\n")
    import platform
    os_name = platform.system()

    if os_name == "Windows":
        print("  Windows:")
        print("  • Settings → Privacy → Camera → allow access")
        print("  • Close other apps using the camera (Teams, Zoom, OBS …)")
        print("  • Try --source 1 if you have multiple cameras")
        print("  • Update camera drivers via Device Manager")
    elif os_name == "Darwin":
        print("  macOS:")
        print("  • System Preferences → Security & Privacy → Camera → enable Terminal")
        print("  • Try --source 1 for an external/USB camera")
        print("  • Run: python run.py --source 0")
    else:
        print("  Linux:")
        print("  • Check:  ls /dev/video*")
        print("  • Add to video group:  sudo usermod -aG video $USER  (re-login after)")
        print("  • List cameras:  v4l2-ctl --list-devices")
        print("  • Try --source 1 or --source /dev/video1")
        print("  • If in Docker/VM, pass the device:  --device /dev/video0:/dev/video0")
        print("  • Install v4l2:  sudo apt install v4l-utils")

    print("\n  Or test with a video file:")
    print("    python run.py --source /path/to/buoy_video.mp4\n")
    sys.exit(1)


# ──────────────────────────────────────────────────────────────────────────────
#  Main loop
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Buoy Tracker – YOLOv8 + ByteTrack + SAM2")
    p.add_argument("--source", default="0",
                   help="Camera index (int), video path, or RTSP URL")
    p.add_argument("--width",  type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p.parse_args()


def draw_fps(frame, fps: float):
    cv2.putText(frame, f"{fps:.1f} fps",
                (frame.shape[1] - 100, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.55,
                (0, 230, 120), 1, cv2.LINE_AA)


def main():
    args = parse_args()

    print("=" * 56)
    print("  Buoy Tracker  |  YOLOv8s · ByteTrack · SAM2")
    print("=" * 56)
    print(f"  Source : {args.source}")
    print(f"  Res    : {args.width}×{args.height}")
    print("  Keys   : Q/ESC=quit  S=screenshot  P=pause  T=trails")
    print("=" * 56)

    cap = open_camera(args.source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep latency low

    tracker      = BuoyTracker()
    paused       = False
    screenshot_n = 0
    frame_prev   = None

    fps_alpha = 0.1
    fps_ema   = 0.0
    t_prev    = time.perf_counter()

    cv2.namedWindow("Buoy Tracker", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Buoy Tracker", args.width, args.height)

    while True:
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):
            break
        if key in (ord('p'), ord('P')):
            paused = not paused
            print("[pause]" if paused else "[resume]")
        if key in (ord('t'), ord('T')):
            tracker._trails.clear()
            print("[trails cleared]")
        if key in (ord('s'), ord('S')) and frame_prev is not None:
            fname = f"screenshot_{screenshot_n:04d}.jpg"
            cv2.imwrite(fname, frame_prev)
            print(f"[screenshot] → {fname}")
            screenshot_n += 1

        if paused:
            if frame_prev is not None:
                cv2.imshow("Buoy Tracker", frame_prev)
            continue

        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended or frame not available.")
            break

        output = tracker.process_frame(frame)

        t_now   = time.perf_counter()
        fps_ema = fps_alpha * (1.0 / max(t_now - t_prev, 1e-6)) + (1 - fps_alpha) * fps_ema
        t_prev  = t_now
        draw_fps(output, fps_ema)

        frame_prev = output
        cv2.imshow("Buoy Tracker", output)

    cap.release()
    cv2.destroyAllWindows()
    print("[done]")


if __name__ == "__main__":
    main()