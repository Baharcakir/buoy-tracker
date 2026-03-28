"""
buoy_tracker/tracker.py
-----------------------
YOLOv8s detection  →  ByteTrack (BoT-SORT style via supervision)  →  SAM2 segmentation

Class mapping (must match your trained model's class indices):
    0: red_buoy        → red
    1: green_buoy      → green
    2: east_cardinal   → gold    (E cardinal: yellow/black)
    3: west_cardinal   → orange  (W cardinal: black/yellow)
    4: north_cardinal  → sky blue (N cardinal: black)
    5: south_cardinal  → magenta  (S cardinal: red/white)

Adjust CLASS_META to match your label order.
"""

import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO, SAM

# ──────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
MODEL_PATH  = "best.pt"     # your trained YOLOv8s weights
SAM2_MODEL  = "sam2_b.pt"   # sam2_t.pt (tiny/faster) or sam2_l.pt (large/slower)
CONF        = 0.35
IOU         = 0.45
DEVICE      = "cpu"         # "cuda" if GPU available

# class_id → (display_label, BGR_colour)
CLASS_META = {
    0: ("EAST BUOY",       (  47,  59, 255)),  # red
    1: ("GREEN BUOY",     (  59, 255,  59)),  # green
    2: ("NORTH CARDINAL",  (   0, 215, 255)),  # gold
    3: ("RED CARDINAL",  (   0, 140, 255)),  # orange
    4: ("SOUTH CARDINAL", ( 255, 191,   0)),  # sky blue
    5: ("WEST CARDINAL", ( 196,  77, 255)),  # magenta
    #east green north red south west
}

MASK_ALPHA = 0.42
TRAIL_LEN  = 45


def _label_tag(class_id: int) -> str:
    name = CLASS_META.get(class_id, (f"class_{class_id}", None))[0]
    return "#" + name.lower().replace(" ", "_")


def _bgr(class_id: int) -> tuple:
    return CLASS_META.get(class_id, ("?", (200, 200, 200)))[1]


class BuoyTracker:

    def __init__(self):
        print("[BuoyTracker] Loading YOLOv8 …")
        self.det_model = YOLO(MODEL_PATH)

        print("[BuoyTracker] Loading SAM2 …")
        self.sam_model = SAM(SAM2_MODEL)

        self.tracker = sv.ByteTrack(
            track_activation_threshold=CONF,
            lost_track_buffer=60,
            minimum_matching_threshold=0.8,
            frame_rate=30,
        )

        self._trails: dict[int, list[tuple[int, int]]] = {}

    # ──────────────────────────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        output = frame.copy()

        # 1 ── YOLO DETECTION ─────────────────────────────────────────────
        results = self.det_model(
            frame, conf=CONF, iou=IOU, device=DEVICE, verbose=False
        )[0]

        detections = sv.Detections.from_ultralytics(results)
        if len(detections) == 0:
            self._draw_hud(output, 0)
            return output

        # 2 ── BYTETRACK ──────────────────────────────────────────────────
        detections = self.tracker.update_with_detections(detections)
        if len(detections) == 0:
            self._draw_hud(output, 0)
            return output

        # 3 ── SAM2  (bbox-constrained segmentation) ──────────────────────
        #
        # The SAM2 predict() call receives `bboxes` in XYXY pixel format.
        # Internally, each box is fed to SAM2's prompt_encoder as a sparse
        # embedding that *constrains* the mask decoder to segment only the
        # region inside that box — it does NOT do free-form segmentation on
        # the whole image.  This is confirmed by the ultralytics source:
        #   SAM.predict() → Predictor.prompt_inference(bboxes=…)
        #
        # We pass one bbox per tracked detection so each buoy gets its own
        # isolated mask.
        #
        boxes_xyxy: list[list[float]] = detections.xyxy.tolist()

        masks_np = self._run_sam2(frame, boxes_xyxy, h, w)

        # 4 ── DRAW ───────────────────────────────────────────────────────
        active_ids: list[int] = []

        for idx in range(len(detections)):
            track_id = int(detections.tracker_id[idx]) \
                if detections.tracker_id is not None else idx
            class_id = int(detections.class_id[idx])
            conf_val = float(detections.confidence[idx])
            x1, y1, x2, y2 = map(int, detections.xyxy[idx])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            color  = _bgr(class_id)
            active_ids.append(track_id)

            # -- segmentation mask
            if masks_np is not None and idx < len(masks_np):
                mask = masks_np[idx]
                self._draw_mask(output, mask, color)
            else:
                # fallback: semi-transparent filled box
                self._draw_box_fallback(output, x1, y1, x2, y2, color)

            # -- motion trail
            trail = self._trails.setdefault(track_id, [])
            trail.append((cx, cy))
            if len(trail) > TRAIL_LEN:
                trail.pop(0)
            self._draw_trail(output, trail, color)

            # -- velocity arrow (over last 6 frames)
            if len(trail) >= 6:
                cv2.arrowedLine(output, trail[-6], (cx, cy),
                                color, 2, tipLength=0.45)

            # -- label:  #east_cardinal · ID:3 · 0.87
            tag = f"{_label_tag(class_id)}  ID:{track_id}  {conf_val:.2f}"
            self._draw_label(output, tag, x1, y2 + 4, color)

        # prune lost tracks
        for tid in [t for t in self._trails if t not in active_ids]:
            del self._trails[tid]

        self._draw_hud(output, len(detections))
        return output

    # ──────────────────────────────────────────────────────────────────────
    #  SAM2 helper
    # ──────────────────────────────────────────────────────────────────────

    def _run_sam2(
        self,
        frame:      np.ndarray,
        boxes_xyxy: list[list[float]],
        h: int,
        w: int,
    ) -> np.ndarray | None:
        """
        Run SAM2 with bounding-box prompts.

        SAM2's prompt_encoder treats each bbox as a hard spatial constraint:
        the mask decoder attends only to the region enclosed by the box.
        We pass all boxes in one forward pass for efficiency; SAM returns
        one mask per box in the same order.

        Returns a (N, H, W) boolean numpy array, or None on failure.
        """
        if not boxes_xyxy:
            return None

        try:
            sam_results = self.sam_model(
                frame,
                bboxes=boxes_xyxy,   # list[list[x1,y1,x2,y2]] – pixel coords
                device=DEVICE,
                verbose=False,
                # imgsz controls the resolution SAM2 internally resizes to;
                # 512 is a good speed/quality balance for real-time use
                imgsz=512,
            )

            if not sam_results or sam_results[0].masks is None:
                return None

            raw = sam_results[0].masks.data.cpu().numpy()  # (N, Hm, Wm)

            # SAM2 may output at a different resolution – resize to frame size
            out = np.zeros((len(raw), h, w), dtype=bool)
            for i, m in enumerate(raw):
                if m.shape[0] != h or m.shape[1] != w:
                    m_resized = cv2.resize(
                        m.astype(np.uint8), (w, h),
                        interpolation=cv2.INTER_NEAREST,
                    )
                else:
                    m_resized = m.astype(np.uint8)
                out[i] = m_resized.astype(bool)

            return out

        except Exception as e:
            print(f"[SAM2] inference error: {e}")
            return None

    # ──────────────────────────────────────────────────────────────────────
    #  Drawing helpers
    # ──────────────────────────────────────────────────────────────────────

    def _draw_mask(self, frame: np.ndarray, mask: np.ndarray, color: tuple):
        """Overlay a boolean mask with alpha blend + contour."""
        colored = np.zeros_like(frame)
        colored[mask] = color
        cv2.addWeighted(colored, MASK_ALPHA, frame, 1.0, 0, dst=frame)
        # crisp contour outline
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(frame, contours, -1, color, 2, cv2.LINE_AA)

    def _draw_box_fallback(self, frame, x1, y1, x2, y2, color):
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, MASK_ALPHA, frame, 1 - MASK_ALPHA, 0, dst=frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    def _draw_trail(self, frame, trail, color):
        n = len(trail)
        for i in range(1, n):
            alpha = 80 + int(175 * i / n)
            c = tuple(min(255, int(ch * 0.55 + alpha * 0.45)) for ch in color)
            cv2.line(frame, trail[i - 1], trail[i], c,
                     max(1, int(3 * i / n)), cv2.LINE_AA)

    def _draw_label(self, frame, text, x, y, color):
        font = cv2.FONT_HERSHEY_DUPLEX
        scale, thick = 0.52, 1
        (tw, th), bl = cv2.getTextSize(text, font, scale, thick)
        pad = 4
        cv2.rectangle(frame,
                       (x - pad, y - th - pad),
                       (x + tw + pad, y + bl + pad),
                       (15, 15, 15), -1)
        cv2.rectangle(frame,
                       (x - pad, y - th - pad),
                       (x + tw + pad, y + bl + pad),
                       color, 1)
        cv2.putText(frame, text, (x, y), font, scale, color, thick, cv2.LINE_AA)

    def _draw_hud(self, frame, n_tracks: int):
        cv2.rectangle(frame, (0, 0), (265, 28), (15, 15, 15), -1)
        cv2.putText(frame, f"BUOYS TRACKED: {n_tracks}",
                    (8, 20), cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    (180, 220, 255), 1, cv2.LINE_AA)
        h, w = frame.shape[:2]
        cv2.putText(frame, "YOLOv8 + ByteTrack + SAM2",
                    (w - 280, h - 10), cv2.FONT_HERSHEY_PLAIN, 0.9,
                    (70, 70, 70), 1, cv2.LINE_AA)