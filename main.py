"""
===============================================================================
  Deep Learning for Area-Based Vacancy Estimation in Heterogeneous
  Unstructured Parking Lots
===============================================================================
  Authors : K. Sai Koushik (1602-22-737-168)
            B. Ram Saravan Reddy (1602-22-737-164)
  Guide   : Mr. R. Dharma Reddy
===============================================================================

  Pipeline
  ────────
  CCTV Frame → Preprocessing (resize / augment) → YOLOv8-Seg detection
             → DeepSORT tracking → ROI geofence mask → IoU / area analysis
             → Vacancy estimation → Dashboard overlay → API / save output

  Supported modes
  ───────────────
  1. Single image  : python parking_detection.py --image path/to/image.jpg
  2. Video file    : python parking_detection.py --video path/to/video.mp4
  3. Live CCTV     : python parking_detection.py --source 0   (webcam index)

  Requirements
  ────────────
  pip install ultralytics deep-sort-realtime opencv-python numpy torch
"""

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
COLOR_ROI         = (255, 255,   0)   # yellow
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
        self._WIN = "Define Parking Regions | L-Click:Add R-Click:Close U:Undo ENTER:Done"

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
        cv2.namedWindow(self._WIN, cv2.WINDOW_NORMAL)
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
        self._WIN   = "Sample Car Size | Drag box over ONE car | ENTER to confirm"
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
        cv2.namedWindow(self._WIN, cv2.WINDOW_NORMAL)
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
    """

    def __init__(self, car_w: int, car_l: int, step: int = 5, gap: int = 7):
        self.car_w = car_w
        self.car_l = car_l
        self.step  = step
        self.gap   = gap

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
                best_box, best_area = None, 0

                for ang in test_angles:
                    rw = self.car_w * 0.85
                    rl = self.car_l * 0.85
                    rect = ((float(sx), float(sy)), (rw, rl), ang)
                    box  = np.int32(cv2.boxPoints(rect))

                    tmp = np.zeros_like(search_map)
                    cv2.fillPoly(tmp, [box], 255)

                    inter     = cv2.bitwise_and(tmp, search_map)
                    inter_a   = cv2.countNonZero(inter)
                    box_area   = rw * rl

                    if inter_a > box_area * 0.90:
                        veh_touch = cv2.countNonZero(cv2.bitwise_and(tmp, vehicle_mask))
                        if veh_touch == 0 and inter_a > best_area:
                            best_area = inter_a
                            best_box  = box

                if best_box is not None:
                    results.append((best_box, best_area))
                    eraser = np.zeros_like(search_map)
                    cv2.fillPoly(eraser, [best_box], 255)
                    gap_k  = cv2.getStructuringElement(cv2.MORPH_RECT,
                                                       (self.gap, self.gap))
                    eraser = cv2.dilate(eraser, gap_k)
                    search_map = cv2.bitwise_and(search_map,
                                                 cv2.bitwise_not(eraser))
        return results


# ─────────────────────────────────────────────────────────────────────────────
# ParkingSystem — main orchestrator
# ─────────────────────────────────────────────────────────────────────────────
class ParkingSystem:

    def __init__(self, model_path: str = "best.pt",
                 output_dir: str = "output",
                 save_video: bool = True,
                 api_mode: bool = False,
                 augment_weather: bool = False):
        self.model_path      = model_path
        self.output_dir      = Path(output_dir)
        self.save_video      = save_video
        self.api_mode        = api_mode
        self.augment_weather = augment_weather

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model      = None
        self.tracker    = None
        self.roi_pts_list: list[np.ndarray] = []
        self.roi_mask   = None
        self.car_w      = 40
        self.car_l      = 80
        self.packer     = None
        self.metrics_log: list[dict] = []

        self._load_model()
        self._init_tracker()

    def _load_model(self):
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics is required")
        self.model = YOLO(self.model_path)

    def _init_tracker(self):
        if DEEPSORT_AVAILABLE:
            self.tracker = DeepSort(max_age=30, n_init=3, nn_budget=100,
                                    embedder="mobilenet", half=True,
                                    bgr=True)
        else:
            self.tracker = None

    # ── UPDATED: Dynamic Preprocessing for Screen Size ────────────────────────
    @staticmethod
    def preprocess(frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        
        # Try to detect your actual screen height
        screen_h = 1080 
        try:
            import tkinter as tk
            root = tk.Tk()
            screen_h = root.winfo_screenheight()
            root.destroy()
        except:
            pass

        # Target 90% of your screen height so it fills the view but fits
        target_h = int(screen_h * 0.90)
        
        # Scale based on height to keep aspect ratio perfect
        scale = target_h / h
        new_w = int(w * scale)
        new_h = target_h
        
        return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _build_roi_mask(self, shape: tuple):
        self.roi_mask = np.zeros(shape[:2], dtype=np.uint8)
        for pts in self.roi_pts_list:
            cv2.fillPoly(self.roi_mask, [pts], 255)

    def setup_interactive(self, frame: np.ndarray):
        frame = self.preprocess(frame)
        roi_mgr = ROIManager(frame)
        self.roi_pts_list = roi_mgr.select()
        self._build_roi_mask(frame.shape)

        sampler = CarSizeSampler(frame)
        self.car_w, self.car_l = sampler.sample()
        self.packer = VacancyPacker(self.car_w, self.car_l)

    def setup_auto(self, frame: np.ndarray, roi_polygons=None):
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

    def _detect(self, frame: np.ndarray):
        results = self.model(frame, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                             retina_masks=True, verbose=False)
        boxes, masks, class_ids = [], [], []
        if results and results[0].boxes is not None:
            r = results[0]
            for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
                cls = int(r.boxes.cls[i].item())
                if cls not in VEHICLE_CLASSES:
                    continue
                boxes.append(box.astype(int))
                class_ids.append(cls)
                if r.masks is not None and i < len(r.masks.xy):
                    masks.append(r.masks.xy[i])
                else:
                    masks.append(None)
        return boxes, masks, class_ids

    def _track(self, frame: np.ndarray, boxes: list, class_ids: list):
        if self.tracker is None or not boxes:
            return []
        detections = []
        for box, cls in zip(boxes, class_ids):
            x1, y1, x2, y2 = box
            detections.append(([x1, y1, x2 - x1, y2 - y1], 1.0, str(VEHICLE_CLASSES.get(cls, "vehicle"))))
        tracks = self.tracker.update_tracks(detections, frame=frame)
        return [(t.track_id, *map(int, t.to_ltrb())) for t in tracks if t.is_confirmed()]

    def _build_vehicle_mask(self, shape: tuple, boxes: list, masks: list) -> np.ndarray:
        vmask = np.zeros(shape[:2], dtype=np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = box
            bm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.rectangle(bm, (x1, y1), (x2, y2), 255, -1)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(bm, self.roi_mask))
        for seg in masks:
            if seg is None or len(seg) == 0: continue
            sm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.fillPoly(sm, [np.array(seg, np.int32)], 255)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(sm, self.roi_mask))
        return vmask

    def _clean_vacant(self, vehicle_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vacant = cv2.bitwise_and(self.roi_mask, cv2.bitwise_not(vehicle_mask))
        k15    = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN,  k15)
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_CLOSE, k15)
        kcar   = cv2.getStructuringElement(cv2.MORPH_RECT, (self.car_w, self.car_w))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN, kcar)
        kgap   = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        excl   = cv2.dilate(vehicle_mask, kgap)
        safe   = cv2.bitwise_and(vacant, cv2.bitwise_not(excl))
        return vacant, safe

    def _render(self, frame: np.ndarray, masks, boxes, class_ids, tracks, vacant_slots, stats) -> np.ndarray:
        overlay = frame.copy()
        h, w = frame.shape[:2]
        for i, seg in enumerate(masks):
            if seg is None or len(seg) == 0: continue
            area = cv2.contourArea(seg.astype(np.float32))
            if area < MIN_AREA_PX: continue
            color = (COLOR_SMALL if area < 2000 else COLOR_MEDIUM if area < 8000 else COLOR_LARGE)
            cm = np.zeros_like(frame); cm[:] = color
            bm = np.zeros((h, w), np.uint8)
            cv2.fillPoly(bm, [np.array(seg, np.int32)], 255)
            mask3 = bm > 0
            overlay[mask3] = (overlay[mask3] * 0.45 + cm[mask3] * 0.55).astype(np.uint8)
        for box, _ in vacant_slots:
            cv2.fillPoly(overlay, [box], COLOR_VACANT)
            cv2.polylines(overlay, [box], True, (0, 255, 0), 2)
        out = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        cv2.polylines(out, self.roi_pts_list, True, COLOR_ROI, 2)
        for (tid, x1, y1, x2, y2) in tracks:
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_TRACK, 1)
            cv2.putText(out, f"ID:{tid}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TRACK, 1)
        return self._draw_dashboard(out, stats)

    @staticmethod
    def _draw_dashboard(frame: np.ndarray, stats: dict) -> np.ndarray:
        db_h, db_w = 175, 440
        db_ov = frame.copy()
        cv2.rectangle(db_ov, (10, 10), (10 + db_w, 10 + db_h), DASHBOARD_COLOR, -1)
        frame = cv2.addWeighted(db_ov, 0.45, frame, 0.55, 0)
        cv2.rectangle(frame, (10, 10), (10 + db_w, 10 + db_h), (255, 255, 255), 1)
        F = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, "PARKING METRICS", (20, 38), F, 0.72, (255, 255, 255), 2)
        cv2.putText(frame, f"Available  : {stats['available_pct']:.1f}%", (20, 72), F, 0.68, (0, 255, 0), 2)
        cv2.putText(frame, f"Occupied   : {stats['occupied_pct']:.1f}%", (20, 102), F, 0.68, COLOR_OCCUPIED, 2)
        cv2.putText(frame, f"Vehicles   : {stats['total_vehicles']} (S:{stats['small']} M:{stats['medium']} L:{stats['large']})", (20, 132), F, 0.60, (255, 255, 255), 2)
        cv2.putText(frame, f"Vacant slots: {stats['vacant_slots']}", (20, 160), F, 0.60, COLOR_VACANT, 2)
        return frame

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        frame  = self.preprocess(frame)
        frame  = WeatherAugmenter.sharpen(frame) if self.augment_weather else frame
        boxes, masks, class_ids = self._detect(frame)
        tracks = self._track(frame, boxes, class_ids)
        vmask = self._build_vehicle_mask(frame.shape, boxes, masks)
        _, safe_v = self._clean_vacant(vmask)
        vacant_slots = []
        for roi in self.roi_pts_list:
            vacant_slots.extend(self.packer.pack(safe_v, roi, vmask))
        total_roi = int(cv2.countNonZero(self.roi_mask))
        occ_area, vac_area = int(cv2.countNonZero(vmask)), sum(a for _, a in vacant_slots)
        stats = dict(available_pct=round((vac_area/total_roi*100) if total_roi else 0, 2),
                     occupied_pct=round((occ_area/total_roi*100) if total_roi else 0, 2),
                     total_vehicles=len(masks), small=0, medium=0, large=0, vacant_slots=len(vacant_slots))
        return self._render(frame, masks, boxes, class_ids, tracks, vacant_slots, stats), stats

    def save_metrics(self, filename: str = "metrics.json"):
        with open(self.output_dir / filename, "w") as f: json.dump(self.metrics_log, f, indent=2)

    def run_image(self, image_path: str, interactive: bool = True):
        img = cv2.imread(image_path)
        if img is None: raise FileNotFoundError(image_path)
        if interactive: self.setup_interactive(img)
        else: self.setup_auto(img)
        annotated, stats = self.process_frame(img)
        cv2.imwrite(str(self.output_dir / "result.jpg"), annotated)
        if not self.api_mode:
            cv2.namedWindow("Parking Detection", cv2.WINDOW_NORMAL)
            cv2.imshow("Parking Detection", annotated)
            cv2.waitKey(0)
        self.save_metrics()

    def run_video(self, source, interactive: bool = True):
        cap = cv2.VideoCapture(source)
        for _ in range(30): cap.read()
        ret, first = cap.read()
        if interactive: self.setup_interactive(first)
        else: self.setup_auto(first)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ret, frame = cap.read()
            if not ret: break
            annotated, stats = self.process_frame(frame)
            if not self.api_mode:
                cv2.namedWindow("Parking Detection", cv2.WINDOW_NORMAL)
                cv2.imshow("Parking Detection", annotated)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
        cap.release()
        cv2.destroyAllWindows()

def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", type=str)
    src.add_argument("--video", type=str)
    src.add_argument("--source", type=int)
    ap.add_argument("--model", type=str, default="best.pt")
    ap.add_argument("--output", type=str, default="output")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--auto", action="store_true")
    args = ap.parse_args()

    system = ParkingSystem(model_path=args.model, output_dir=args.output, api_mode=args.no_gui)
    if args.image: system.run_image(args.image, interactive=not args.auto)
    else: system.run_video(args.video if args.video else args.source, interactive=not args.auto)

if __name__ == "__main__":
    main()