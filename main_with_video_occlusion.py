

import argparse
import cv2
import math
import time
import json
import os
import datetime
import numpy as np
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Optional imports (graceful degradation when not installed)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed — install with: pip install ultralytics")

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DEEPSORT_AVAILABLE = False
    print("[WARN] deep-sort-realtime not installed — tracking disabled. "
          "Install with: pip install deep-sort-realtime")


# ─────────────────────────────────────────────────────────────────────────────
# Constants & Configuration
# ─────────────────────────────────────────────────────────────────────────────
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

COLOR_VACANT     = (50,  205,  50)   # lime green
COLOR_OCCUPIED   = (0,     0, 200)   # red
COLOR_SMALL      = (200,  50,  50)   # blue
COLOR_MEDIUM     = (0,   165, 255)   # orange
COLOR_LARGE      = (0,     0, 255)   # red
COLOR_ROI        = (255, 255,   0)   # yellow
COLOR_TRACK      = (0,   255, 255)   # cyan
DASHBOARD_COLOR = (0,     0,   0)   # black

CONF_THRESHOLD  = 0.20
IOU_THRESHOLD   = 0.45
MIN_AREA_PX     = 200      # px² — smaller blobs are noise


# ─────────────────────────────────────────────────────────────────────────────
# Weather-Aware Augmentation
# ─────────────────────────────────────────────────────────────────────────────
class WeatherAugmenter:
    """
    Applies simulated weather effects to improve model robustness
    (used during training augmentation and optional live pre-processing).
    """

    @staticmethod
    def add_rain(img: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        """Overlay random rain streaks."""
        rain = img.copy()
        h, w = img.shape[:2]
        n_drops = int(intensity * 800)
        for _ in range(n_drops):
            x1 = np.random.randint(0, w)
            y1 = np.random.randint(0, h)
            x2 = x1 + np.random.randint(-3, 3)
            y2 = y1 + np.random.randint(10, 25)
            cv2.line(rain, (x1, y1), (x2, min(y2, h - 1)),
                     (200, 200, 220), 1, cv2.LINE_AA)
        return cv2.addWeighted(rain, 0.6, img, 0.4, 0)

    @staticmethod
    def add_fog(img: np.ndarray, intensity: float = 0.4) -> np.ndarray:
        """Blend white overlay to simulate fog."""
        fog = np.ones_like(img, dtype=np.uint8) * 255
        return cv2.addWeighted(img, 1 - intensity, fog, intensity, 0)

    @staticmethod
    def add_night(img: np.ndarray, gamma: float = 0.4) -> np.ndarray:
        """Lower brightness to simulate night-time."""
        table = np.array([((i / 255.0) ** gamma) * 255
                          for i in np.arange(256)], dtype=np.uint8)
        return cv2.LUT(img, table)

    @staticmethod
    def sharpen(img: np.ndarray) -> np.ndarray:
        """Unsharp mask for better edge visibility under blur."""
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.5, blur, -0.5, 0)


# ─────────────────────────────────────────────────────────────────────────────
# ROI Manager — Interactive polygon geofence selection
# ─────────────────────────────────────────────────────────────────────────────
class ROIManager:
    """
    Allows the operator to interactively draw one or more polygonal parking
    regions on the first video frame.  These regions form the geofence used
    for all subsequent vacancy calculations.
    """

    def __init__(self, frame: np.ndarray):
        self.frame = frame.copy()
        self.polygons: list[list[tuple]] = []
        self._current: list[tuple] = []
        self._WIN = "Define Parking Regions  |  L-Click:Add  R-Click:Close  U:Undo  ENTER:Done"

    def _redraw(self):
        tmp = self.frame.copy()
        cv2.putText(tmp, "L-Click: add point | R-Click: close shape | U: undo | ENTER: finish",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        for poly in self.polygons:
            arr = np.array(poly, np.int32)
            ov  = tmp.copy()
            cv2.fillPoly(ov, [arr], (0, 100, 0))
            cv2.addWeighted(ov, 0.35, tmp, 0.65, 0, tmp)
            cv2.polylines(tmp, [arr], True, COLOR_ROI, 2)
        if len(self._current) > 1:
            cv2.polylines(tmp, [np.array(self._current)], False, (0, 255, 255), 2)
        for pt in self._current:
            cv2.circle(tmp, pt, 5, (0, 0, 255), -1)
        cv2.imshow(self._WIN, tmp)

    def _on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._current.append((x, y))
            self._redraw()
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(self._current) > 2:
                self.polygons.append(list(self._current))
            self._current.clear()
            self._redraw()

    def select(self) -> list[np.ndarray]:
        cv2.namedWindow(self._WIN)
        cv2.setMouseCallback(self._WIN, self._on_mouse)
        self._redraw()
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):                 # Enter — done
                if len(self._current) > 2:
                    self.polygons.append(list(self._current))
                break
            elif key == ord('u'):               # Undo last point or last polygon
                if self._current:
                    self._current.pop()
                elif self.polygons:
                    self.polygons.pop()
                self._redraw()
        cv2.destroyWindow(self._WIN)

        if not self.polygons:
            h, w = self.frame.shape[:2]
            margin = 10
            self.polygons = [[(margin, margin), (w - margin, margin),
                              (w - margin, h - margin), (margin, h - margin)]]
            print("[INFO] No ROI drawn — using full-frame default.")

        return [np.array(p, np.int32) for p in self.polygons]


# ─────────────────────────────────────────────────────────────────────────────
# Car Size Sampler — let operator calibrate car dimensions on real image
# ─────────────────────────────────────────────────────────────────────────────
class CarSizeSampler:
    """Operator draws a bounding box around one real car to calibrate dimensions."""

    def __init__(self, frame: np.ndarray):
        self.frame  = frame.copy()
        self._box   = []
        self._drawing = False
        self._WIN   = "Sample Car Size  |  Drag box over ONE car  |  ENTER to confirm"
        self.car_w  = 40
        self.car_l  = 80

    def _on_mouse(self, event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drawing = True
            self._box = [(x, y)]
        elif event == cv2.EVENT_MOUSEMOVE and self._drawing:
            tmp = self.frame.copy()
            cv2.rectangle(tmp, self._box[0], (x, y), (0, 255, 0), 2)
            cv2.imshow(self._WIN, tmp)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drawing = False
            self._box.append((x, y))
            tmp = self.frame.copy()
            cv2.rectangle(tmp, self._box[0], self._box[1], (0, 255, 0), 2)
            cv2.putText(tmp, "Press ENTER to confirm", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow(self._WIN, tmp)

    def sample(self) -> tuple[int, int]:
        cv2.namedWindow(self._WIN)
        cv2.setMouseCallback(self._WIN, self._on_mouse)
        tmp = self.frame.copy()
        cv2.putText(tmp, "Drag a box around ONE parked car, then press ENTER",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.imshow(self._WIN, tmp)
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 10):
                break
        cv2.destroyWindow(self._WIN)
        if len(self._box) == 2:
            w = abs(self._box[1][0] - self._box[0][0])
            h = abs(self._box[1][1] - self._box[0][1])
            self.car_w = max(20, min(w, h))
            self.car_l = max(40, max(w, h))
            print(f"[INFO] Car dimensions set → width={self.car_w}px  length={self.car_l}px")
        else:
            print("[INFO] No sample drawn — using default 40×80 px.")
        return self.car_w, self.car_l


# ─────────────────────────────────────────────────────────────────────────────
# Vacancy Packer — greedy area-based slot fitting (core algorithm)
# ─────────────────────────────────────────────────────────────────────────────
class VacancyPacker:
    """
    Fills vacant ROI area with the maximum number of car-sized rectangles
    aligned to the dominant edge angle of each polygon.

    This is the key novelty over existing systems:
     - Works on non-demarcated lots (no painted lines needed)
     - Uses pixel-level vacant mask, not just bounding-box count
     - Outputs area-based utilisation metrics
    """

    def __init__(self, car_w: int, car_l: int, step: int = 5, gap: int = 7):
        self.car_w = car_w
        self.car_l = car_l
        self.step  = step       # pixel stride for greedy search
        self.gap   = gap        # safety buffer between packed slots

    def _dominant_angle(self, pts: np.ndarray) -> float:
        max_len, angle = -1.0, 0.0
        for i in range(len(pts)):
            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
            dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
            ln = dx * dx + dy * dy
            if ln > max_len:
                max_len = ln
                angle = math.degrees(math.atan2(dy, dx))
        return angle

    def pack(self, safe_vacant: np.ndarray, roi_pts: np.ndarray,
             vehicle_mask: np.ndarray) -> list[tuple[np.ndarray, int]]:
        """
        Returns list of (box_4pts, area) for each fitted vacant slot inside
        the given ROI polygon.
        """
        poly_mask = np.zeros(safe_vacant.shape[:2], dtype=np.uint8)
        cv2.fillPoly(poly_mask, [roi_pts], 255)
        local_vacant = cv2.bitwise_and(safe_vacant, poly_mask)

        if cv2.countNonZero(local_vacant) == 0:
            return []

        bx, by, bw, bh = cv2.boundingRect(roi_pts)
        angle = self._dominant_angle(roi_pts)
        test_angles = [angle, angle + 90.0]

        results: list[tuple[np.ndarray, int]] = []
        search_map = local_vacant.copy()

        for sy in range(by, by + bh, self.step):
            for sx in range(bx, bx + bw, self.step):
                if search_map[sy, sx] == 0:
                    continue
                best_box, best_rect, best_area = None, None, 0

                for ang in test_angles:
                    rw = self.car_w * 0.85
                    rl = self.car_l * 0.85
                    rect = ((float(sx), float(sy)), (rw, rl), ang)
                    box  = np.int32(cv2.boxPoints(rect))

                    # Localized optimization
                    min_x = max(0, np.min(box[:, 0]))
                    max_x = min(search_map.shape[1], np.max(box[:, 0]))
                    min_y = max(0, np.min(box[:, 1]))
                    max_y = min(search_map.shape[0], np.max(box[:, 1]))

                    if min_x >= max_x or min_y >= max_y:
                        continue
                    
                    box_shifted = box - np.array([min_x, min_y])
                    tmp = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
                    cv2.fillPoly(tmp, [box_shifted], 255)
                    
                    search_slice = search_map[min_y:max_y, min_x:max_x]
                    inter = cv2.bitwise_and(tmp, search_slice)
                    inter_a = cv2.countNonZero(inter)
                    box_area = rw * rl

                    if inter_a > box_area * 0.90:
                        veh_slice = vehicle_mask[min_y:max_y, min_x:max_x]
                        veh_touch = cv2.countNonZero(cv2.bitwise_and(tmp, veh_slice))
                        if veh_touch == 0 and inter_a > best_area:
                            best_area = inter_a
                            best_box  = box
                            best_rect = rect

                if best_box is not None:
                    # Create the segmented car shape based on the best fitting rect params
                    (cx, cy), (w, h), angle = best_rect
                    
                    # Normalize points for a generic car shape (top-down)
                    pts = np.array([
                        [-0.35, -0.45], [-0.15, -0.50], [ 0.15, -0.50], [ 0.35, -0.45],
                        [ 0.45, -0.25], [ 0.42,  0.00], [ 0.45,  0.25], 
                        [ 0.35,  0.45], [ 0.15,  0.50], [-0.15,  0.50], [-0.35,  0.45],
                        [-0.45,  0.25], [-0.42,  0.00], [-0.45, -0.25]
                    ])
                    # Scale to dimensions
                    scaled_pts = pts * np.array([w, h])
                    # Rotate by angle
                    theta = math.radians(angle)
                    cos_t, sin_t = math.cos(theta), math.sin(theta)
                    rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
                    rotated_pts = np.dot(scaled_pts, rot_mat.T)
                    # Translate
                    rotated_pts += np.array([cx, cy])
                    
                    car_poly = np.int32(rotated_pts)
                    results.append((car_poly, best_area))
                    
                    # Localized eraser
                    min_x = max(0, np.min(best_box[:, 0]) - self.gap)
                    max_x = min(search_map.shape[1], np.max(best_box[:, 0]) + self.gap)
                    min_y = max(0, np.min(best_box[:, 1]) - self.gap)
                    max_y = min(search_map.shape[0], np.max(best_box[:, 1]) + self.gap)
                    
                    if min_x < max_x and min_y < max_y:
                        box_shifted = best_box - np.array([min_x, min_y])
                        eraser_slice = np.zeros((max_y - min_y, max_x - min_x), dtype=np.uint8)
                        cv2.fillPoly(eraser_slice, [box_shifted], 255)
                        gap_k = cv2.getStructuringElement(cv2.MORPH_RECT, (self.gap, self.gap))
                        eraser_slice = cv2.dilate(eraser_slice, gap_k)
                        search_map[min_y:max_y, min_x:max_x] = cv2.bitwise_and(
                            search_map[min_y:max_y, min_x:max_x], 
                            cv2.bitwise_not(eraser_slice)
                        )
        return results


# ─────────────────────────────────────────────────────────────────────────────
# ParkingSystem — main orchestrator
# ─────────────────────────────────────────────────────────────────────────────
class ParkingSystem:
    """
    Full pipeline:
      load model → select ROIs → per-frame detection → tracking
      → vacancy packing → dashboard → save metrics
    """

    def __init__(self, model_path: str = "best.pt",
                 output_dir: str = "output",
                 save_video: bool = True,
                 api_mode: bool = False,
                 augment_weather: bool = False):
        self.model_path      = model_path
        self.output_dir      = Path(output_dir)
        self.save_video      = save_video
        self.api_mode        = api_mode          # suppress all windows
        self.augment_weather = augment_weather

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # State set later
        self.model      = None
        self.tracker    = None
        self.roi_pts_list: list[np.ndarray] = []
        self.roi_mask   = None
        self.car_w      = 40
        self.car_l      = 80
        self.packer     = None
        self.metrics_log: list[dict] = []
        
        # Tracking history for moving vs parked
        self.track_centers = {}
        self.frame_count = 0
        
        # Performance caches
        self.cached_vacant_slots = []
        self.cached_metrics = None
        self.pack_interval = 15  # Recompute heavy vacancy packing every 15 frames

        self._load_model()
        self._init_tracker()

    # ── model loading ─────────────────────────────────────────────────────────
    def _load_model(self):
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics is required: pip install ultralytics")
        try:
            self.model = YOLO(self.model_path)
            print(f"[INFO] YOLO model loaded from '{self.model_path}'")
        except Exception as exc:
            raise RuntimeError(f"Failed to load model '{self.model_path}': {exc}") from exc

    # ── Built-in Tracker ──────────────────────────────────────────────────────
    def _init_tracker(self):
        self.tracker = None
        print("[INFO] Using YOLO built-in ByteTrack (extremely fast) instead of DeepSORT.")

    # ── preprocessing ─────────────────────────────────────────────────────────
    @staticmethod
    def preprocess(frame: np.ndarray, target_w: int = 1024) -> np.ndarray:
        h, w = frame.shape[:2]
        new_h = int(h * target_w / w)
        return cv2.resize(frame, (target_w, new_h))

    # ── build ROI mask from polygon list ──────────────────────────────────────
    def _build_roi_mask(self, shape: tuple):
        self.roi_mask = np.zeros(shape[:2], dtype=np.uint8)
        for pts in self.roi_pts_list:
            cv2.fillPoly(self.roi_mask, [pts], 255)

    # ── interactive setup (ROI + car size calibration) ────────────────────────
    def setup_interactive(self, frame: np.ndarray):
        frame = self.preprocess(frame)
        print("\n[SETUP] ROI selection ...")
        roi_mgr = ROIManager(frame)
        self.roi_pts_list = roi_mgr.select()
        self._build_roi_mask(frame.shape)

        print("\n[SETUP] Car size calibration ...")
        sampler = CarSizeSampler(frame)
        self.car_w, self.car_l = sampler.sample()
        self.packer = VacancyPacker(self.car_w, self.car_l)

    # ── non-interactive setup for automated / API use ─────────────────────────
    def setup_auto(self, frame: np.ndarray,
                   roi_polygons: list[list[tuple]] | None = None):
        frame = self.preprocess(frame)
        if roi_polygons:
            self.roi_pts_list = [np.array(p, np.int32) for p in roi_polygons]
        else:
            h, w = frame.shape[:2]
            m = 10
            self.roi_pts_list = [np.array([(m, m), (w - m, m),
                                           (w - m, h - m), (m, h - m)], np.int32)]
        self._build_roi_mask(frame.shape)
        self.packer = VacancyPacker(self.car_w, self.car_l)

    # ── per-frame inference ───────────────────────────────────────────────────
    def _detect(self, frame: np.ndarray):
        """
        Run YOLOv8 segmentation.
        Returns: boxes (N×4 xyxy), masks (list of xy arrays), class_ids (N,)
        """
        results = self.model.track(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                             retina_masks=False, verbose=False, persist=True, tracker="bytetrack.yaml")
        boxes, masks, class_ids = [], [], []
        self._current_tracks = []
        
        if results and results[0].boxes is not None:
            r = results[0]
            has_ids = r.boxes.id is not None
            if has_ids:
                ids = r.boxes.id.cpu().numpy().astype(int)
                
            for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
                cls = int(r.boxes.cls[i].item())
                if cls not in VEHICLE_CLASSES:
                    continue
                ibox = box.astype(int)
                boxes.append(ibox)
                class_ids.append(cls)
                
                if has_ids:
                    self._current_tracks.append((ids[i], ibox[0], ibox[1], ibox[2], ibox[3]))
                
                if r.masks is not None and len(r.masks.xy) > i:
                    masks.append(r.masks.xy[i])
                else:
                    masks.append(None)
        return boxes, masks, class_ids

    # ── Tracking update ───────────────────────────────────────────────────────
    def _track(self, frame: np.ndarray, boxes: list, class_ids: list):
        """Returns list of (track_id, x1, y1, x2, y2)."""
        return getattr(self, "_current_tracks", [])

    # ── build vehicle mask ────────────────────────────────────────────────────
    def _build_vehicle_mask(self, shape: tuple,
                             boxes: list, masks: list) -> np.ndarray:
        vmask = np.zeros(shape[:2], dtype=np.uint8)
        # Bounding-box pass (handles occluded / split segmentations)
        for box in boxes:
            x1, y1, x2, y2 = box
            bm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.rectangle(bm, (x1, y1), (x2, y2), 255, -1)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(bm, self.roi_mask))
        # Segmentation-mask pass (pixel-perfect)
        for seg in masks:
            if seg is None or len(seg) == 0:
                continue
            sm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.fillPoly(sm, [np.array(seg, np.int32)], 255)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(sm, self.roi_mask))
        return vmask

    # ── morphological cleanup ─────────────────────────────────────────────────
    def _clean_vacant(self, vehicle_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vacant = cv2.bitwise_and(self.roi_mask,
                                 cv2.bitwise_not(vehicle_mask))
        k15    = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN,  k15)
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_CLOSE, k15)
        # Strict car-width filter
        kcar   = cv2.getStructuringElement(cv2.MORPH_RECT,
                                           (self.car_w, self.car_w))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN, kcar)
        # Safety exclusion zone around vehicles
        kgap   = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        excl   = cv2.dilate(vehicle_mask, kgap)
        safe   = cv2.bitwise_and(vacant, cv2.bitwise_not(excl))
        return vacant, safe

    # ── render overlay ────────────────────────────────────────────────────────
    def _render(self, frame: np.ndarray,
                masks: list, boxes: list, class_ids: list,
                tracks: list,
                vacant_slots: list[tuple[np.ndarray, int]],
                stats: dict) -> np.ndarray:
        overlay = frame.copy()
        h, w    = frame.shape[:2]

        # Segmentation masks (colour-coded by size)
        for i, seg in enumerate(masks):
            if seg is None or len(seg) == 0:
                continue
            area = cv2.contourArea(seg.astype(np.float32))
            if area < MIN_AREA_PX:
                continue
            color = (COLOR_SMALL if area < 2000
                     else COLOR_MEDIUM if area < 8000
                     else COLOR_LARGE)
            cm = np.zeros_like(frame)
            cm[:] = color
            bm = np.zeros((h, w), np.uint8)
            cv2.fillPoly(bm, [np.array(seg, np.int32)], 255)
            mask3 = bm > 0
            overlay[mask3] = (overlay[mask3] * 0.45
                              + cm[mask3] * 0.55).astype(np.uint8)

        # Vacant slot pads
        for box, _ in vacant_slots:
            cv2.fillPoly(overlay, [box], COLOR_VACANT)
            cv2.polylines(overlay, [box], True, (0, 255, 0), 2)

        # Blend overlay → frame
        out = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)

        # ROI borders
        cv2.polylines(out, self.roi_pts_list, True, COLOR_ROI, 2)

        # Tracking IDs (Only on parked cars, and no bounding boxes)
        for (tid, x1, y1, x2, y2) in tracks:
            # Add text with a shadow for readability at top-left of the mask
            cv2.putText(out, f"ID:{tid}", (x1, y1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(out, f"ID:{tid}", (x1, y1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # Dashboard
        out = self._draw_dashboard(out, stats)
        return out

    @staticmethod
    def _draw_dashboard(frame: np.ndarray, stats: dict) -> np.ndarray:
        db_h, db_w = 175, 440
        db_ov = frame.copy()
        cv2.rectangle(db_ov, (10, 10), (10 + db_w, 10 + db_h),
                      DASHBOARD_COLOR, -1)
        frame = cv2.addWeighted(db_ov, 0.45, frame, 0.55, 0)
        cv2.rectangle(frame, (10, 10), (10 + db_w, 10 + db_h),
                      (255, 255, 255), 1)

        F = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "PARKING METRICS",
                    (20, 38), F, 0.72, (255, 255, 255), 2)
        cv2.putText(frame, f"Available  : {stats['available_pct']:.1f}%",
                    (20, 72), F, 0.68, (0, 255, 0), 2)
        cv2.putText(frame, f"Occupied   : {stats['occupied_pct']:.1f}%",
                    (20, 102), F, 0.68, COLOR_OCCUPIED, 2)
        cv2.putText(frame,
                    f"Vehicles   : {stats['total_vehicles']}  "
                    f"(S:{stats['small']} M:{stats['medium']} L:{stats['large']})",
                    (20, 132), F, 0.60, (255, 255, 255), 2)
        cv2.putText(frame, f"Vacant slots: {stats['vacant_slots']}",
                    (20, 160), F, 0.60, COLOR_VACANT, 2)
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, ts, (db_w - 50, 30), F, 0.50, (180, 180, 180), 1)
        return frame

    # ── single-frame processing ───────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Core per-frame pipeline. Returns (annotated_frame, stats_dict).
        """
        self.frame_count += 1
        frame  = self.preprocess(frame)
        frame  = WeatherAugmenter.sharpen(frame) if self.augment_weather else frame
        boxes, masks, class_ids = self._detect(frame)
        tracks = self._track(frame, boxes, class_ids)

        # 1. Update track history and identify moving cars
        moving_track_ids = set()
        parked_track_ids = set()
        
        for (tid, x1, y1, x2, y2) in tracks:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            hist = self.track_centers.setdefault(tid, [])
            hist.append((cx, cy, self.frame_count))
            
            # keep history up to 30 frames
            if len(hist) > 30:
                hist.pop(0)
            
            # measure velocity if history > 5 frames
            if len(hist) > 5:
                start_cx, start_cy, start_f = hist[0]
                dist = math.hypot(cx - start_cx, cy - start_cy)
                frames_elapsed = self.frame_count - start_f
                speed = dist / frames_elapsed if frames_elapsed > 0 else 0
                
                if speed > 1.0: # moves > 1 pixel per frame
                    moving_track_ids.add(tid)
                else:
                    parked_track_ids.add(tid)
            else:
                parked_track_ids.add(tid)

        # 2. Filter out moving vehicles from boxes & masks
        filtered_boxes = []
        filtered_masks = []
        filtered_class_ids = []
        
        for i, box in enumerate(boxes):
            best_iou = 0
            best_tid = None
            
            bx1, by1, bx2, by2 = box
            box_area = max(0, bx2 - bx1) * max(0, by2 - by1)
            
            for (tid, tx1, ty1, tx2, ty2) in tracks:
                ix1, iy1 = max(bx1, tx1), max(by1, ty1)
                ix2, iy2 = min(bx2, tx2), min(by2, ty2)
                interArea = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                trk_area = max(0, tx2 - tx1) * max(0, ty2 - ty1)
                iou = interArea / float(box_area + trk_area - interArea + 1e-5)
                
                if iou > best_iou:
                    best_iou, best_tid = iou, tid
            
            # If matched track is moving, skip it so it doesn't take up occupied space
            if best_iou > 0.3 and best_tid in moving_track_ids:
                continue
                
            filtered_boxes.append(box)
            filtered_masks.append(masks[i])
            filtered_class_ids.append(class_ids[i])

        boxes = filtered_boxes
        masks = filtered_masks
        class_ids = filtered_class_ids

        vmask = self._build_vehicle_mask(frame.shape, boxes, masks)

        # Vehicle size counts (fast, done every frame)
        small = medium = large = 0
        for seg in masks:
            if seg is None or len(seg) == 0:
                continue
            area = cv2.contourArea(seg.astype(np.float32))
            if   area < 2000: small  += 1
            elif area < 8000: medium += 1
            else:             large  += 1

        # Heavy operations only every N frames or first frame
        if self.frame_count % self.pack_interval == 1 or self.cached_metrics is None:
            _, safe_v = self._clean_vacant(vmask)

            # Pack vacant slots across all ROIs
            vacant_slots: list[tuple[np.ndarray, int]] = []
            for roi in self.roi_pts_list:
                vacant_slots.extend(self.packer.pack(safe_v, roi, vmask))

            # Area-based utilisation
            total_roi = int(cv2.countNonZero(self.roi_mask))
            occ_area  = int(cv2.countNonZero(vmask))
            vac_area  = sum(a for _, a in vacant_slots)
            occ_pct   = (occ_area / total_roi * 100) if total_roi else 0.0
            avail_pct = (vac_area / total_roi * 100) if total_roi else 0.0

            stats = dict(
                available_pct  = round(avail_pct, 2),
                occupied_pct   = round(occ_pct,   2),
                total_vehicles = small + medium + large,
                small=small, medium=medium, large=large,
                vacant_slots   = len(vacant_slots),
                timestamp      = datetime.datetime.now().isoformat(),
            )
            
            # Update cache
            self.cached_vacant_slots = vacant_slots
            self.cached_metrics = stats
        else:
            # Re-use cached complex metrics, but update basic fast ones
            vacant_slots = self.cached_vacant_slots
            stats = self.cached_metrics.copy()
            stats['total_vehicles'] = small + medium + large
            stats['small'] = small
            stats['medium'] = medium
            stats['large'] = large
            stats['timestamp'] = datetime.datetime.now().isoformat()

        parked_tracks = [t for t in tracks if t[0] in parked_track_ids]
        annotated = self._render(frame, masks, boxes, class_ids,
                                 parked_tracks, vacant_slots, stats)
        self.metrics_log.append(stats)
        return annotated, stats

    # ── save JSON metrics ─────────────────────────────────────────────────────
    def save_metrics(self, filename: str = "metrics.json"):
        out = self.output_dir / filename
        with open(out, "w") as f:
            json.dump(self.metrics_log, f, indent=2)
        print(f"[INFO] Metrics saved → {out}")

    # ── image mode ───────────────────────────────────────────────────────────
    def run_image(self, image_path: str, interactive: bool = True):
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        if interactive:
            self.setup_interactive(img)
        else:
            self.setup_auto(img)

        annotated, stats = self.process_frame(img)
        print(f"\n[RESULT] Available={stats['available_pct']}%  "
              f"Occupied={stats['occupied_pct']}%  "
              f"Vehicles={stats['total_vehicles']}  "
              f"Vacant slots={stats['vacant_slots']}")

        out_path = str(self.output_dir / "result.jpg")
        cv2.imwrite(out_path, annotated)
        print(f"[INFO] Result saved → {out_path}")
        self.save_metrics()

        if not self.api_mode:
            cv2.imshow("Parking Detection  [any key to exit]", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return annotated, stats

    # ── video / live CCTV mode ────────────────────────────────────────────────
    def run_video(self, source, interactive: bool = True):
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        # CHANGE: Skip first 30 frames to bypass initial black frames/fade-ins
        print("[INFO] Initializing video and skipping warmup frames...")
        for _ in range(30):
            cap.read()

        ret, first = cap.read()
        
        # CHANGE: Verify that the frame is not empty
        if not ret or first is None:
            cap.release()
            raise RuntimeError("Could not read a valid frame from the video source. Check codecs or file path.")

        if interactive:
            self.setup_interactive(first)
        else:
            self.setup_auto(first)

        # Video writer
        vw = None
        if self.save_video:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not fps or fps < 1 or math.isnan(fps):
                fps = 30.0
                
            processed_first = self.preprocess(first)
            fh, fw = processed_first.shape[:2]
            out_v = str(self.output_dir / "output_video.mp4")
            # Using mp4v but explicitly setting exact fps
            vw   = cv2.VideoWriter(out_v,
                                   cv2.VideoWriter_fourcc(*"mp4v"),
                                   fps, (fw, fh))
            print(f"[INFO] Writing output video → {out_v} at {fps} FPS")

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind to start after setup
        frame_idx = 0
        t0 = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, stats = self.process_frame(frame)
            frame_idx += 1

            if vw:
                vw.write(annotated)

            if not self.api_mode:
                cv2.imshow("Parking Detection  [Q to quit]", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            if frame_idx % 30 == 0:
                elapsed = time.time() - t0
                fps_cur = frame_idx / elapsed
                print(f"[INFO] Frame {frame_idx}  FPS={fps_cur:.1f}  "
                      f"Available={stats['available_pct']}%  "
                      f"Vehicles={stats['total_vehicles']}")

        cap.release()
        if vw:
            vw.release()
        cv2.destroyAllWindows()
        self.save_metrics()
        print(f"[DONE] Processed {frame_idx} frames.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description="Smart Parking Detection — YOLOv8-Seg + DeepSORT")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image",   type=str, help="Path to input image")
    src.add_argument("--video",   type=str, help="Path to video file")
    src.add_argument("--source", type=int, help="Camera index (0 = webcam)")
    ap.add_argument("--model",   type=str, default="best.pt",
                    help="YOLO model weights (default: best.pt)")
    ap.add_argument("--output",   type=str, default="output",
                    help="Output directory (default: output/)")
    ap.add_argument("--no-gui",   action="store_true",
                    help="Suppress all OpenCV windows (API/headless mode)")
    ap.add_argument("--augment-weather", action="store_true",
                    help="Apply sharpening pre-process (improves foggy/night frames)")
    ap.add_argument("--auto",    action="store_true",
                    help="Skip interactive setup and use full-frame ROI")
    args = ap.parse_args()

    system = ParkingSystem(
        model_path      = args.model,
        output_dir      = args.output,
        save_video      = True,
        api_mode        = args.no_gui,
        augment_weather = args.augment_weather,
    )

    interactive = not args.auto

    if args.image:
        system.run_image(args.image, interactive=interactive)
    else:
        src_input = args.video if args.video else args.source
        system.run_video(src_input, interactive=interactive)


if __name__ == "__main__":
    main()