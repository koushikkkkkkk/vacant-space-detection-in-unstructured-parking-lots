import argparse
import cv2
import math
import time
import json
import os
import datetime
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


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
DASHBOARD_COLOR  = (0,     0,   0)   # black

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
        fog = np.ones_like(img, dtype=np.uint8) * 255
        return cv2.addWeighted(img, 1 - intensity, fog, intensity, 0)

    @staticmethod
    def add_night(img: np.ndarray, gamma: float = 0.4) -> np.ndarray:
        table = np.array([((i / 255.0) ** gamma) * 255
                          for i in np.arange(256)], dtype=np.uint8)
        return cv2.LUT(img, table)

    @staticmethod
    def sharpen(img: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(img, (0, 0), 3)
        return cv2.addWeighted(img, 1.5, blur, -0.5, 0)


# ─────────────────────────────────────────────────────────────────────────────
# ROI Manager — Interactive polygon geofence selection
# ─────────────────────────────────────────────────────────────────────────────
class ROIManager:
    """
    Allows the operator to interactively draw one or more polygonal parking
    regions on the first video frame.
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
            if key in (13, 10):
                if len(self._current) > 2:
                    self.polygons.append(list(self._current))
                break
            elif key == ord('u'):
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
# Car Size Sampler — manual calibration (kept for backward compatibility)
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
# AutoBBoxCapture — Automatic incoming-car bounding box capture
# ─────────────────────────────────────────────────────────────────────────────
class AutoBBoxCapture:
    """
    Detects an incoming car by tracking its real entry behavior:

    1. Car first appears PARTIALLY at the frame edge — small/clipped bbox
    2. As it drives in, bounding box GROWS and position CHANGES
    3. Once the car is FULLY visible (no edge clipping), bbox stabilises
    4. That stable fully-visible bbox is captured as the reference slot size

    An "incoming" car is identified by:
      - Position changing across frames (it's moving)
      - Bounding box area growing (transitioning from partial to full)
      - Eventually becoming fully visible (bbox away from all edges)

    This replaces the manual CarSizeSampler step.

    Parameters
    ----------
    model           : pre-loaded YOLO model instance (reuses ParkingSystem's model)
    edge_margin_ratio : fraction of frame dimension used as edge margin (default 0.03)
    stable_frames_needed : consecutive stable fully-visible frames required (default 8)
    size_variation_threshold : max coefficient of variation allowed (default 0.10)
    conf_threshold  : minimum detection confidence (default 0.35)
    match_distance  : max centre-distance as fraction of diagonal to match
                      same car across frames (default 0.15)
    min_growth_frames : minimum frames where bbox was growing (partial phase)
                        before we start the stable-capture phase (default 3)
    movement_threshold : minimum pixels/frame to consider a car moving (default 1.5)
    """

    # Tracking states for each candidate car
    STATE_ENTERING = "entering"     # partial at edge, bbox growing
    STATE_MOVING = "moving"         # fully visible but moving (bbox may be growing)
    STATE_CAPTURING = "capturing"   # fully visible, stopped/stable, collecting sizes
    STATE_LOCKED = "locked"         # done

    def __init__(self,
                 model,
                 edge_margin_ratio: float = 0.03,
                 stable_frames_needed: int = 6,
                 size_variation_threshold: float = 0.15,
                 conf_threshold: float = 0.35,
                 match_distance: float = 0.15,
                 min_growth_frames: int = 2,
                 movement_threshold: float = 2.0,
                 parked_discard_frames: int = 40):

        self.model = model
        self.edge_margin_ratio = edge_margin_ratio
        self.stable_frames_needed = stable_frames_needed
        self.size_variation_threshold = size_variation_threshold
        self.conf_threshold = conf_threshold
        self.match_distance = match_distance
        self.min_growth_frames = min_growth_frames
        self.movement_threshold = movement_threshold
        self.parked_discard_frames = parked_discard_frames

        # Internal state
        self._candidates: dict = {}       # track_id -> candidate info
        self._next_id: int = 0
        self._locked: bool = False
        self._result: Optional[tuple[int, int]] = None
        self._frames_processed: int = 0
        self._tracked_id: Optional[int] = None  # ID of the car being captured

    # ── public API ────────────────────────────────────────────────────────

    def process(self, frame: np.ndarray) -> tuple[bool, Optional[tuple[int, int]]]:
        """
        Feed one BGR frame.

        Returns
        -------
        (done, slot_size)
            done      : True once a stable bbox has been captured.
            slot_size : (width, height) in pixels, or None if not ready.
        """
        if self._locked:
            return True, self._result

        self._frames_processed += 1
        h_frame, w_frame = frame.shape[:2]
        margin_x = self.edge_margin_ratio * w_frame
        margin_y = self.edge_margin_ratio * h_frame
        diag = np.sqrt(w_frame ** 2 + h_frame ** 2)

        # Run YOLO detection
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        has_masks = results.masks is not None

        # Extract all vehicle detections
        detections = []
        for i, box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            if cls_id not in VEHICLE_CLASSES:
                continue
            conf = float(box.conf[0])
            if conf < self.conf_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            abw = x2 - x1  # axis-aligned bbox dims — used for edge/area
            abh = y2 - y1
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            area = abw * abh

            is_partial = (x1 <= margin_x or y1 <= margin_y or
                          x2 >= w_frame - margin_x or y2 >= h_frame - margin_y)

            # True car dimensions come from the rotated rect around the
            # segmentation mask when available. An axis-aligned YOLO bbox
            # around an angled car is inflated (up to √2×) and would
            # produce oversized slot masks downstream.
            true_w, true_h = abw, abh
            if has_masks and i < len(results.masks.xy):
                seg_pts = np.array(results.masks.xy[i], dtype=np.float32)
                if len(seg_pts) >= 3:
                    try:
                        (_, _), (rw, rh), _ = cv2.minAreaRect(seg_pts)
                        if rw > 0 and rh > 0:
                            true_w = float(min(rw, rh))
                            true_h = float(max(rw, rh))
                    except cv2.error:
                        pass

            detections.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "w": true_w, "h": true_h, "cx": cx, "cy": cy,
                "area": area, "conf": conf,
                "is_partial": is_partial,
            })

        # Match detections to existing candidates
        matched_cands = set()
        matched_dets = set()

        for cid, cand in self._candidates.items():
            prev_cx, prev_cy = cand["last_centre"]
            best_dist = float("inf")
            best_idx = None

            for i, det in enumerate(detections):
                if i in matched_dets:
                    continue
                dist = np.sqrt((det["cx"] - prev_cx) ** 2 +
                               (det["cy"] - prev_cy) ** 2)
                if dist < best_dist and dist < self.match_distance * diag:
                    best_dist = dist
                    best_idx = i

            if best_idx is not None:
                matched_cands.add(cid)
                matched_dets.add(best_idx)
                det = detections[best_idx]
                self._update_candidate(cid, det, best_dist)

        # Create new candidates from unmatched detections
        # Partial = car entering at edge, Fully visible = car already in frame
        # IMPORTANT: newly-created candidates must also be added to
        # matched_cands so the pruning step below does not delete them
        # on their very first frame.
        for i, det in enumerate(detections):
            if i in matched_dets:
                continue
            if det["is_partial"]:
                # Car entering at edge — classic incoming car
                new_cid = self._create_candidate(det, initial_state=self.STATE_ENTERING)
            else:
                # Fully visible new detection — could be a moving car
                # already in frame (e.g. entered during warmup)
                new_cid = self._create_candidate(det, initial_state=self.STATE_MOVING)
            matched_cands.add(new_cid)

        # Remove candidates that weren't matched (car lost) or discarded (parked)
        lost = [cid for cid in self._candidates
                if cid not in matched_cands or
                self._candidates[cid].get("state") == "discard"]
        for cid in lost:
            if cid == self._tracked_id:
                self._tracked_id = None
            del self._candidates[cid]

        # Check if any candidate has locked
        for cid, cand in self._candidates.items():
            if cand["state"] == self.STATE_LOCKED:
                avg_w = int(round(np.mean(cand["stable_widths"])))
                avg_h = int(round(np.mean(cand["stable_heights"])))
                self._result = (avg_w, avg_h)
                self._locked = True
                self._tracked_id = cid
                print(f"\n[AutoBBox] ✓ Locked slot size: {avg_w} × {avg_h} px  "
                      f"(after {self._frames_processed} frames, "
                      f"entered over {cand['growth_frames']} partial frames)")
                return True, self._result

        return False, None

    def reset(self):
        """Full reset to capture a new car."""
        self._candidates.clear()
        self._next_id = 0
        self._locked = False
        self._result = None
        self._frames_processed = 0
        self._tracked_id = None

    @property
    def is_locked(self) -> bool:
        return self._locked

    @property
    def slot_size(self) -> Optional[tuple[int, int]]:
        return self._result

    @property
    def tracked_centre(self) -> Optional[tuple[float, float]]:
        """
        Centre of the car currently being tracked (for rendering).
        Only returns a centre when we have real confidence the candidate
        is moving — cumulative displacement must exceed a minimum so that
        parked-car jitter can never produce a green INCOMING box.
        """
        MIN_DISP_PX = 20.0  # cumulative pixels moved since first sighting

        # Fast-path: a committed _tracked_id. Still gated on cum-disp so
        # that a candidate which was incorrectly promoted upstream can't
        # leak through here.
        if self._tracked_id is not None and self._tracked_id in self._candidates:
            cand = self._candidates[self._tracked_id]
            if cand.get("cumulative_disp", 0.0) >= MIN_DISP_PX:
                return cand["last_centre"]
        # CAPTURING candidates — already passed upstream gates, but
        # double-check cum-disp here as belt-and-braces.
        for cand in self._candidates.values():
            if (cand["state"] == self.STATE_CAPTURING and
                    cand.get("cumulative_disp", 0.0) >= MIN_DISP_PX):
                return cand["last_centre"]
        # MOVING: require real cumulative displacement AND multiple moving frames
        for cand in self._candidates.values():
            if (cand["state"] == self.STATE_MOVING and
                    cand.get("movement_frames", 0) >= 2 and
                    cand.get("cumulative_disp", 0.0) >= MIN_DISP_PX):
                return cand["last_centre"]
        # ENTERING: same strict displacement gate
        for cand in self._candidates.values():
            if (cand["state"] == self.STATE_ENTERING and
                    cand["growth_frames"] >= 2 and
                    cand.get("cumulative_disp", 0.0) >= MIN_DISP_PX):
                return cand["last_centre"]
        return None

    @property
    def progress(self) -> str:
        if self._locked:
            return f"DONE - slot size = {self._result[0]} x {self._result[1]}"
        # Find the most advanced candidate
        best_state = None
        best_info = ""
        for cand in self._candidates.values():
            if cand["state"] == self.STATE_CAPTURING:
                n = len(cand["stable_widths"])
                best_info = f"Capturing: {n}/{self.stable_frames_needed} stable frames"
                best_state = self.STATE_CAPTURING
            elif cand["state"] == self.STATE_MOVING and best_state != self.STATE_CAPTURING:
                mf = cand.get("movement_frames", 0)
                best_info = f"Moving car detected: tracking ({mf} frames)"
                best_state = self.STATE_MOVING
            elif (cand["state"] == self.STATE_ENTERING and
                  best_state not in (self.STATE_CAPTURING, self.STATE_MOVING)):
                best_info = f"Car entering: {cand['growth_frames']} frames tracked"
                best_state = self.STATE_ENTERING
        if not best_info:
            return "Waiting for incoming car..."
        return best_info

    # ── internal helpers ──────────────────────────────────────────────────

    def _create_candidate(self, det: dict, initial_state: str = "entering") -> int:
        """Create a new candidate from a detection. Returns the new candidate id."""
        cid = self._next_id
        self._next_id += 1
        self._candidates[cid] = {
            "state": initial_state,
            "last_centre": (det["cx"], det["cy"]),
            "last_area": det["area"],
            "last_w": det["w"],
            "last_h": det["h"],
            "growth_frames": 1 if initial_state == self.STATE_ENTERING else 0,
            "movement_frames": 0,    # frames where car was confirmed moving
            "centre_history": [(det["cx"], det["cy"])],
            "stable_widths": [],
            "stable_heights": [],
        }
        return cid

    def _update_candidate(self, cid: int, det: dict, dist: float):
        """Update an existing candidate with a new detection."""
        cand = self._candidates[cid]
        curr_area = det["area"]

        # Update position
        cand["centre_history"].append((det["cx"], det["cy"]))
        if len(cand["centre_history"]) > 30:
            cand["centre_history"].pop(0)

        # Smoothed speed over the last ~5 frames (instantaneous speed is
        # too noisy — parked-car bbox jitter routinely exceeds 1 px/frame).
        history = cand["centre_history"]
        n_window = min(6, len(history))
        if n_window >= 2:
            p_old = history[-n_window]
            p_new = history[-1]
            smoothed_dist = math.hypot(p_new[0] - p_old[0], p_new[1] - p_old[1])
            smoothed_speed = smoothed_dist / (n_window - 1)
        else:
            smoothed_speed = 0.0

        # Cumulative straight-line displacement from the oldest tracked
        # position. Used as the "really moved" gate — a jittering parked
        # car stays near the origin and can never satisfy this.
        if len(history) >= 2:
            x0, y0 = history[0]
            xN, yN = history[-1]
            cumulative_disp = math.hypot(xN - x0, yN - y0)
        else:
            cumulative_disp = 0.0
        cand["cumulative_disp"] = cumulative_disp

        is_moving = smoothed_speed > self.movement_threshold

        cand["last_centre"] = (det["cx"], det["cy"])
        cand["last_area"] = curr_area
        cand["last_w"] = det["w"]
        cand["last_h"] = det["h"]

        if is_moving:
            cand["movement_frames"] = cand.get("movement_frames", 0) + 1

        if cand["state"] == self.STATE_ENTERING:
            # Car is entering from edge: partial AND actually moving.
            # A parked car whose bbox happens to touch a frame edge will
            # be "partial" every frame — we must NOT count bbox jitter
            # as growth, or it will be mis-classified as incoming.
            if is_moving:
                cand["growth_frames"] += 1

            # Require real cumulative displacement before transitioning,
            # so a nudged parked car can never graduate to CAPTURING.
            cumulative_disp = 0.0
            if len(cand["centre_history"]) >= 2:
                p0 = cand["centre_history"][0]
                pN = cand["centre_history"][-1]
                cumulative_disp = math.hypot(pN[0] - p0[0], pN[1] - p0[1])
            min_disp_px = max(45.0, 1.0 * min(det["w"], det["h"]))

            # Transition to CAPTURING when car becomes fully visible
            if (not det["is_partial"] and
                    cand["growth_frames"] >= self.min_growth_frames and
                    cumulative_disp >= min_disp_px):
                cand["state"] = self.STATE_CAPTURING
                cand["stable_widths"].append(det["w"])
                cand["stable_heights"].append(det["h"])
                self._tracked_id = cid
                print(f"[AutoBBox] Car entered fully after "
                      f"{cand['growth_frames']} partial frames "
                      f"(moved {cumulative_disp:.0f}px) - "
                      f"now capturing stable size...")

            # If a parked-at-edge car never actually moves, discard it
            if (len(cand["centre_history"]) > self.parked_discard_frames and
                    cand["growth_frames"] < self.min_growth_frames):
                cand["state"] = "discard"

        elif cand["state"] == self.STATE_MOVING:
            # Car was fully visible from the start — confirm it's moving
            # by watching for consistent movement over several frames.
            # (movement_frames is already incremented at the top of this
            # method whenever is_moving is True.)
            movement_frames = cand.get("movement_frames", 0)
            min_disp_px = max(45.0, 1.0 * min(det["w"], det["h"]))

            # If car has been moving for enough frames AND has actually
            # travelled a real distance from its first position, it's an
            # incoming car — transition to CAPTURING. The cum-disp gate
            # is critical: parked-car bbox jitter can inflate
            # movement_frames but can NEVER produce straight-line
            # displacement away from the origin.
            if (movement_frames >= self.min_growth_frames and
                    not det["is_partial"] and
                    cumulative_disp >= min_disp_px):
                cand["state"] = self.STATE_CAPTURING
                cand["stable_widths"].append(det["w"])
                cand["stable_heights"].append(det["h"])
                self._tracked_id = cid
                print(f"[AutoBBox] Moving car detected (tracked for "
                      f"{movement_frames} frames, moved "
                      f"{cumulative_disp:.0f}px) - capturing size...")

            # Parked-car cleanup: if after N frames the candidate still
            # hasn't drifted away from its first position, it's a parked
            # car with noisy detections — discard it. Using cumulative
            # displacement instead of movement_frames, because jitter
            # inflates the latter but not the former.
            if (len(cand["centre_history"]) > self.parked_discard_frames and
                    cumulative_disp < min_disp_px):
                cand["state"] = "discard"

        elif cand["state"] == self.STATE_CAPTURING:
            if det["is_partial"]:
                # Car went back to partial (left frame?) — discard
                print(f"[AutoBBox] Tracked car became partial again - resetting.")
                cand["state"] = self.STATE_ENTERING
                cand["stable_widths"].clear()
                cand["stable_heights"].clear()
                cand["growth_frames"] = 0
                cand["movement_frames"] = 0
                self._tracked_id = None
                return

            cand["stable_widths"].append(det["w"])
            cand["stable_heights"].append(det["h"])

            if len(cand["stable_widths"]) >= self.stable_frames_needed:
                if self._is_stable(cand["stable_widths"], cand["stable_heights"]):
                    cand["state"] = self.STATE_LOCKED
                else:
                    # Unstable — keep only the last few and continue
                    half = self.stable_frames_needed // 2
                    cand["stable_widths"] = cand["stable_widths"][-half:]
                    cand["stable_heights"] = cand["stable_heights"][-half:]
                    print(f"[AutoBBox] Size not yet stable - continuing capture...")

    def _is_stable(self, widths: list, heights: list) -> bool:
        """Check coefficient of variation for both width and height."""
        w_arr = np.array(widths)
        h_arr = np.array(heights)
        cv_w = w_arr.std() / (w_arr.mean() + 1e-9)
        cv_h = h_arr.std() / (h_arr.mean() + 1e-9)
        return (cv_w < self.size_variation_threshold and
                cv_h < self.size_variation_threshold)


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
        test_angles = [angle + i * 15.0 for i in range(12)]

        # PRECOMPUTE templates to avoid doing cv2.fillPoly inside the inner loop ~15,000 times!
        # This resolves the severe FPS lag you were experiencing.
        templates = []
        rw = self.car_w * 0.85
        rl = self.car_l * 0.85
        box_area = rw * rl
        for ang in test_angles:
            rect = ((0.0, 0.0), (rw, rl), ang)
            box  = np.int32(cv2.boxPoints(rect))
            
            min_x, max_x = np.min(box[:, 0]), np.max(box[:, 0])
            min_y, max_y = np.min(box[:, 1]), np.max(box[:, 1])
            tw = max_x - min_x
            th = max_y - min_y
            if tw <= 0 or th <= 0: continue
            
            box_shifted = box - np.array([min_x, min_y])
            tmp = np.zeros((th, tw), dtype=np.uint8)
            cv2.fillPoly(tmp, [box_shifted], 255)
            # The center of the box in the `tmp` image is at offset -min_x, -min_y
            cx_offset = -min_x
            cy_offset = -min_y
            templates.append((ang, tmp, box_shifted, tw, th, cx_offset, cy_offset))

        results: list[tuple[np.ndarray, int]] = []
        search_map = local_vacant.copy()
        map_h, map_w = search_map.shape

        for sy in range(by, by + bh, self.step):
            for sx in range(bx, bx + bw, self.step):
                if search_map[sy, sx] == 0:
                    continue
                best_box, best_rect, best_area = None, None, 0

                for ang, tmp, box_shifted, tw, th, cx_offset, cy_offset in templates:
                    min_x = sx - cx_offset
                    max_x = min_x + tw
                    min_y = sy - cy_offset
                    max_y = min_y + th
                    
                    if min_x < 0 or max_x > map_w or min_y < 0 or max_y > map_h:
                        continue
                        
                    search_slice = search_map[min_y:max_y, min_x:max_x]
                    inter = cv2.bitwise_and(tmp, search_slice)
                    inter_a = cv2.countNonZero(inter)
                    
                    if inter_a > box_area * 0.90:
                        veh_slice = vehicle_mask[min_y:max_y, min_x:max_x]
                        veh_touch = cv2.countNonZero(cv2.bitwise_and(tmp, veh_slice))
                        if veh_touch == 0 and inter_a > best_area:
                            best_area = inter_a
                            rect = ((float(sx), float(sy)), (rw, rl), ang)
                            best_box = np.int32(cv2.boxPoints(rect))
                            best_rect = rect

                if best_box is not None:
                    (cx, cy), (w, h), angle = best_rect

                    pts = np.array([
                        [-0.35, -0.45], [-0.15, -0.50], [ 0.15, -0.50], [ 0.35, -0.45],
                        [ 0.45, -0.25], [ 0.42,  0.00], [ 0.45,  0.25],
                        [ 0.35,  0.45], [ 0.15,  0.50], [-0.15,  0.50], [-0.35,  0.45],
                        [-0.45,  0.25], [-0.42,  0.00], [-0.45, -0.25]
                    ])
                    scaled_pts = pts * np.array([w, h])
                    theta = math.radians(angle)
                    cos_t, sin_t = math.cos(theta), math.sin(theta)
                    rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
                    rotated_pts = np.dot(scaled_pts, rot_mat.T)
                    rotated_pts += np.array([cx, cy])

                    car_poly = np.int32(rotated_pts)
                    results.append((car_poly, best_area))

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

    Supports three car-size calibration modes:
      1. interactive  — manual ROI + manual bounding box (original)
      2. auto         — full-frame ROI + default size (headless)
      3. auto_bbox    — manual ROI + AUTOMATIC car size from incoming car (NEW)
    """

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
        self.pack_interval = 15

        # ── Auto bbox capture state ──────────────────────────────────────
        self._auto_bbox_capturer: Optional[AutoBBoxCapture] = None
        self._auto_bbox_phase: bool = False   # True while waiting for car
        self._roi_ready: bool = False         # True once ROI is selected

        # Cached ROI dominant angle (for uniform car-shaped occupied masks)
        self._cached_roi_angle: Optional[float] = None

        self._load_model()
        self._init_tracker()

    # ── model loading ─────────────────────────────────────────────────────
    def _load_model(self):
        if not YOLO_AVAILABLE:
            raise ImportError("ultralytics is required: pip install ultralytics")
        try:
            self.model = YOLO(self.model_path)
            print(f"[INFO] YOLO model loaded from '{self.model_path}'")
        except Exception as exc:
            raise RuntimeError(f"Failed to load model '{self.model_path}': {exc}") from exc

    # ── Built-in Tracker ──────────────────────────────────────────────────
    def _init_tracker(self):
        self.tracker = None
        print("[INFO] Using YOLO built-in ByteTrack (extremely fast) instead of DeepSORT.")

    # ── preprocessing ─────────────────────────────────────────────────────
    @staticmethod
    def preprocess(frame: np.ndarray, target_w: int = 1024) -> np.ndarray:
        h, w = frame.shape[:2]
        new_h = int(h * target_w / w)
        return cv2.resize(frame, (target_w, new_h))

    # ── build ROI mask from polygon list ──────────────────────────────────
    def _build_roi_mask(self, shape: tuple):
        self.roi_mask = np.zeros(shape[:2], dtype=np.uint8)
        for pts in self.roi_pts_list:
            cv2.fillPoly(self.roi_mask, [pts], 255)
        # invalidate cached angle so it recomputes from the new ROI
        self._cached_roi_angle = None

    # ── dominant angle of first ROI polygon (cached) ─────────────────────
    def _roi_dominant_angle(self) -> float:
        if self._cached_roi_angle is not None:
            return self._cached_roi_angle
        if not self.roi_pts_list:
            return 0.0
        pts = self.roi_pts_list[0]
        max_len, angle = -1.0, 0.0
        for i in range(len(pts)):
            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
            dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
            ln = dx * dx + dy * dy
            if ln > max_len:
                max_len = ln
                angle = math.degrees(math.atan2(dy, dx))
        self._cached_roi_angle = angle
        return angle

    # ── estimate orientation angle for a detected car ────────────────────
    @staticmethod
    def _estimate_car_angle(seg, roi_angle: float,
                            bbox: tuple) -> float:
        """
        Return the angle (degrees) to pass to _make_car_polygon so the
        template's long axis aligns with the car's long axis.

        Preference order:
          1. cv2.minAreaRect on the segmentation mask (true tilted angle)
          2. ROI dominant angle + bbox aspect ratio (axis-aligned fallback)

        The template's long side is along +Y at angle=0, and rotation is
        applied as math.radians(angle_deg) through a standard 2×2 matrix,
        so to align +Y with an image-space direction d=(dx,dy) we need
        angle = atan2(dy, dx) - 90°.
        """
        if seg is not None and len(seg) >= 3:
            try:
                pts = np.array(seg, dtype=np.float32)
                rect = cv2.minAreaRect(pts)
                corners = cv2.boxPoints(rect)
                e1 = corners[1] - corners[0]
                e2 = corners[2] - corners[1]
                len1 = float(np.hypot(e1[0], e1[1]))
                len2 = float(np.hypot(e2[0], e2[1]))
                long_edge = e1 if len1 >= len2 else e2
                long_angle = math.degrees(math.atan2(float(long_edge[1]),
                                                     float(long_edge[0])))
                return long_angle - 90.0
            except cv2.error:
                pass

        # Fallback: axis-aligned bbox + ROI dominant angle
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        return roi_angle if bh >= bw else roi_angle + 90.0

    # ── generate uniform car-shaped polygon (same template as VacancyPacker)
    @staticmethod
    def _make_car_polygon(cx: float, cy: float,
                          car_w: float, car_l: float,
                          angle_deg: float) -> np.ndarray:
        pts = np.array([
            [-0.35, -0.45], [-0.15, -0.50], [ 0.15, -0.50], [ 0.35, -0.45],
            [ 0.45, -0.25], [ 0.42,  0.00], [ 0.45,  0.25],
            [ 0.35,  0.45], [ 0.15,  0.50], [-0.15,  0.50], [-0.35,  0.45],
            [-0.45,  0.25], [-0.42,  0.00], [-0.45, -0.25]
        ])
        # car_w = short side (width), car_l = long side (length)
        scaled = pts * np.array([car_w * 0.85, car_l * 0.85])
        theta = math.radians(angle_deg)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
        rotated = np.dot(scaled, rot.T) + np.array([cx, cy])
        return np.int32(rotated)

    # ── SETUP MODE 1: interactive (original — manual ROI + manual car size)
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

    # ── SETUP MODE 2: auto (headless — full-frame ROI, default car size)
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

    # ── SETUP MODE 3: auto_bbox (NEW — manual ROI, automatic car size) ───
    def setup_auto_bbox(self, frame: np.ndarray,
                        roi_polygons: list[list[tuple]] | None = None,
                        edge_margin_ratio: float = 0.03,
                        stable_frames_needed: int = 8,
                        size_variation_threshold: float = 0.10):
        """
        Select ROI interactively (or from provided polygons), then enter
        the auto-capture phase: the system watches for an incoming car
        that is fully visible and uses its bounding box as the slot size.

        The packer is NOT initialised here — it is created automatically
        once the incoming car's size is locked in.
        """
        frame = self.preprocess(frame)

        # Step 1: ROI selection (interactive or provided)
        if roi_polygons:
            self.roi_pts_list = [np.array(p, np.int32) for p in roi_polygons]
            print("[SETUP] ROI loaded from provided polygons.")
        else:
            print("\n[SETUP] ROI selection ...")
            roi_mgr = ROIManager(frame)
            self.roi_pts_list = roi_mgr.select()

        self._build_roi_mask(frame.shape)
        self._roi_ready = True

        # Step 2: Create the auto bbox capturer (reuses existing model)
        self._auto_bbox_capturer = AutoBBoxCapture(
            model=self.model,
            edge_margin_ratio=edge_margin_ratio,
            stable_frames_needed=stable_frames_needed,
            size_variation_threshold=size_variation_threshold,
        )
        self._auto_bbox_phase = True
        self.packer = None  # Will be created once car size is captured

        print("\n[SETUP] Waiting for an incoming car to auto-calibrate slot size...")
        print("        The car must be FULLY visible (not cut off at edges).")
        print("        System will lock in the size after stable detection.\n")

    # ── auto bbox capture frame handler (called during capture phase) ─────
    def _process_auto_bbox_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        During auto-bbox phase: run the capturer on each frame.
        Shows a waiting overlay with progress info.
        Once locked, initialise the packer and switch to normal processing.

        Returns (annotated_frame, stats_dict) just like process_frame().
        """
        frame = self.preprocess(frame)

        done, slot_size = self._auto_bbox_capturer.process(frame)

        # ── draw waiting overlay ──────────────────────────────────────
        overlay = frame.copy()

        # Draw ROI border so user can see it
        cv2.polylines(overlay, self.roi_pts_list, True, COLOR_ROI, 2)

        # Draw the safe zone (edge margin indicator)
        h, w = frame.shape[:2]
        margin_x = int(self._auto_bbox_capturer.edge_margin_ratio * w)
        margin_y = int(self._auto_bbox_capturer.edge_margin_ratio * h)
        cv2.rectangle(overlay,
                      (margin_x, margin_y),
                      (w - margin_x, h - margin_y),
                      (0, 255, 255), 1)

        # Draw uniform red car-shaped masks for parked cars, and a green
        # bounding box on the tracked incoming car.
        # During calibration the slot size is not locked yet, so we use
        # the median of all vehicle detections to size the red masks.
        tracked_centre = self._auto_bbox_capturer.tracked_centre
        results = self.model(frame, conf=CONF_THRESHOLD, verbose=False)[0]
        if results.boxes is not None:
            vehicle_boxes = []   # list of (x1,y1,x2,y2)
            vehicle_segs  = []   # list of seg polygon (or None) per detection
            has_masks = results.masks is not None
            for i, box in enumerate(results.boxes):
                cls_id = int(box.cls[0])
                if cls_id not in VEHICLE_CLASSES:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                vehicle_boxes.append((x1, y1, x2, y2))
                if has_masks and i < len(results.masks.xy):
                    vehicle_segs.append(results.masks.xy[i])
                else:
                    vehicle_segs.append(None)

            roi_angle = self._roi_dominant_angle()
            temp_car_w, temp_car_l = None, None

            for idx, (x1, y1, x2, y2) in enumerate(vehicle_boxes):
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)

                # Check if this is the car being tracked by the capturer.
                # Use a tight in-frame radius (half the detection size)
                # instead of the cross-frame match_distance, otherwise
                # nearby parked cars get labelled as the incoming one.
                is_tracked = False
                if tracked_centre is not None:
                    dist = np.sqrt((cx - tracked_centre[0]) ** 2 +
                                   (cy - tracked_centre[1]) ** 2)
                    tight_radius = 0.5 * min(bw, bh)
                    if dist < tight_radius:
                        is_tracked = True

                if is_tracked:
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(overlay, "INCOMING", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    
                    seg_in = vehicle_segs[idx]
                    temp_car_w = float(min(bw, bh))
                    temp_car_l = float(max(bw, bh))
                    if seg_in is not None and len(seg_in) >= 3:
                        try:
                            pts_in = np.array(seg_in, dtype=np.float32)
                            (_, _), (rw, rh), _ = cv2.minAreaRect(pts_in)
                            if rw > 0 and rh > 0:
                                temp_car_w = float(min(rw, rh))
                                temp_car_l = float(max(rw, rh))
                        except cv2.error:
                            pass
                else:
                    seg = vehicle_segs[idx]
                    
                    if seg is not None and len(seg) >= 3:
                        pts_v = np.array(seg, dtype=np.int32)
                        cv2.fillPoly(overlay, [pts_v], COLOR_OCCUPIED)
                        cv2.polylines(overlay, [pts_v], True, (0, 0, 200), 2)
                    else:
                        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_OCCUPIED, -1)
                        cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 200), 2)

            # --- Live Generation of Vacant Slots while tracking incoming car ---
            if temp_car_w is not None and temp_car_l is not None:
                self.car_w = max(20, int(temp_car_w))
                self.car_l = max(40, int(temp_car_l))
                
                # Only run the expensive packer algorithm periodically to avoid stuttering
                if self._auto_bbox_capturer._frames_processed % self.pack_interval == 1 or not self.cached_vacant_slots:
                    tmp_packer = VacancyPacker(self.car_w, self.car_l)
                    temp_boxes = [[int(bx1), int(by1), int(bx2), int(by2)] for bx1, by1, bx2, by2 in vehicle_boxes]
                    vmask = self._build_vehicle_mask(frame.shape, temp_boxes, vehicle_segs)
                    _, safe_v = self._clean_vacant(vmask)
                    temp_vacant = []
                    for roi in self.roi_pts_list:
                        temp_vacant.extend(tmp_packer.pack(safe_v, roi, vmask))
                    self.cached_vacant_slots = temp_vacant
                
                if hasattr(self, 'cached_vacant_slots') and self.cached_vacant_slots:
                    for box, _ in self.cached_vacant_slots:
                        cv2.fillPoly(overlay, [box], COLOR_VACANT)
                        cv2.polylines(overlay, [box], True, (0, 255, 0), 2)

        # Progress info box
        progress = self._auto_bbox_capturer.progress
        db_h, db_w = 100, 500
        db_ov = overlay.copy()
        cv2.rectangle(db_ov, (10, 10), (10 + db_w, 10 + db_h),
                      (0, 0, 0), -1)
        overlay = cv2.addWeighted(db_ov, 0.6, overlay, 0.4, 0)
        cv2.rectangle(overlay, (10, 10), (10 + db_w, 10 + db_h),
                      (255, 255, 255), 1)

        F = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(overlay, "AUTO CALIBRATION - Waiting for incoming car",
                    (20, 38), F, 0.55, (0, 255, 255), 2)
        cv2.putText(overlay, progress,
                    (20, 65), F, 0.55, (255, 255, 255), 1)
        cv2.putText(overlay, "GREEN = incoming car  |  RED = parked",
                    (20, 90), F, 0.45, (200, 200, 200), 1)

        stats = {
            "phase": "auto_bbox_capture",
            "progress": progress,
            "available_pct": 0.0,
            "occupied_pct": 0.0,
            "total_vehicles": 0,
            "small": 0, "medium": 0, "large": 0,
            "vacant_slots": 0,
            "timestamp": datetime.datetime.now().isoformat(),
        }

        if done:
            # ── Car size captured! Initialise the packer ──────────────
            bbox_w, bbox_h = slot_size
            self.car_w = min(bbox_w, bbox_h)   # width = shorter side
            self.car_l = max(bbox_w, bbox_h)   # length = longer side
            self.packer = VacancyPacker(self.car_w, self.car_l)
            self._auto_bbox_phase = False

            print(f"[SETUP] ✓ Auto calibration complete!")
            print(f"        car_w = {self.car_w} px,  car_l = {self.car_l} px")
            print(f"        Switching to normal parking detection...\n")

            # Draw success message
            cv2.putText(overlay,
                        f"LOCKED: {self.car_w} x {self.car_l} px",
                        (20, 65), F, 0.6, (0, 255, 0), 2)

            # Draw reference rectangle
            ref_x, ref_y = w - self.car_l - 20, 20
            cv2.rectangle(overlay,
                          (ref_x, ref_y),
                          (ref_x + self.car_l, ref_y + self.car_w),
                          (0, 255, 0), 2)
            cv2.putText(overlay, "Ref size", (ref_x, ref_y - 5),
                        F, 0.45, (0, 255, 0), 1)

            stats["phase"] = "auto_bbox_locked"
            stats["car_w"] = self.car_w
            stats["car_l"] = self.car_l

        return overlay, stats

    # ── per-frame inference ───────────────────────────────────────────────
    def _detect(self, frame: np.ndarray):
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

    # ── Tracking update ───────────────────────────────────────────────────
    def _track(self, frame: np.ndarray, boxes: list, class_ids: list):
        return getattr(self, "_current_tracks", [])

    # ── build vehicle mask ────────────────────────────────────────────────
    def _build_vehicle_mask(self, shape: tuple,
                             boxes: list, masks: list) -> np.ndarray:
        vmask = np.zeros(shape[:2], dtype=np.uint8)
        for box in boxes:
            x1, y1, x2, y2 = box
            bm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.rectangle(bm, (x1, y1), (x2, y2), 255, -1)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(bm, self.roi_mask))
        for seg in masks:
            if seg is None or len(seg) == 0:
                continue
            sm = np.zeros(shape[:2], dtype=np.uint8)
            cv2.fillPoly(sm, [np.array(seg, np.int32)], 255)
            vmask = cv2.bitwise_or(vmask, cv2.bitwise_and(sm, self.roi_mask))
        return vmask

    # ── morphological cleanup ─────────────────────────────────────────────
    def _clean_vacant(self, vehicle_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vacant = cv2.bitwise_and(self.roi_mask,
                                 cv2.bitwise_not(vehicle_mask))
        k15    = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN,  k15)
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_CLOSE, k15)
        kcar_size = max(5, int(self.car_w * 0.85))
        kcar   = cv2.getStructuringElement(cv2.MORPH_RECT, (kcar_size, kcar_size))
        vacant = cv2.morphologyEx(vacant, cv2.MORPH_OPEN, kcar)
        kgap   = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        excl   = cv2.dilate(vehicle_mask, kgap)
        safe   = cv2.bitwise_and(vacant, cv2.bitwise_not(excl))
        return vacant, safe

    # ── render overlay ────────────────────────────────────────────────────
    def _render(self, frame: np.ndarray,
                masks: list, boxes: list, class_ids: list,
                tracks: list,
                vacant_slots: list[tuple[np.ndarray, int]],
                stats: dict) -> np.ndarray:
        overlay = frame.copy()

        # Draw a red car-shaped polygon on each detected vehicle, properly scaled
        # to the actual size of the vehicle instead of using a global uniform slot size.
        # Orientation: use cv2.minAreaRect on the segmentation mask when
        # available (gives the real tilted angle of the car), otherwise
        # fall back to ROI dominant angle + bbox aspect.
        roi_angle = self._roi_dominant_angle()
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box

            seg = masks[i] if i < len(masks) else None
            
            if seg is not None and len(seg) >= 3:
                pts_v = np.array(seg, dtype=np.int32)
                cv2.fillPoly(overlay, [pts_v], COLOR_OCCUPIED)
                cv2.polylines(overlay, [pts_v], True, (0, 0, 200), 2)
            else:
                cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), COLOR_OCCUPIED, -1)
                cv2.rectangle(overlay, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 200), 2)

        for box, _ in vacant_slots:
            cv2.fillPoly(overlay, [box], COLOR_VACANT)
            cv2.polylines(overlay, [box], True, (0, 255, 0), 2)

        out = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        cv2.polylines(out, self.roi_pts_list, True, COLOR_ROI, 2)

        for (tid, x1, y1, x2, y2) in tracks:
            cv2.putText(out, f"ID:{tid}", (x1, y1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
            cv2.putText(out, f"ID:{tid}", (x1, y1 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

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

    # ── single-frame processing ───────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Core per-frame pipeline.  Returns (annotated_frame, stats_dict).

        If in auto_bbox_phase, delegates to the capture handler instead.
        """
        # ── Auto-bbox capture phase: waiting for incoming car ─────────
        if self._auto_bbox_phase:
            return self._process_auto_bbox_frame(frame)

        # ── Normal processing ─────────────────────────────────────────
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

            if len(hist) > 30:
                hist.pop(0)

            if len(hist) > 5:
                start_cx, start_cy, start_f = hist[0]
                dist = math.hypot(cx - start_cx, cy - start_cy)
                frames_elapsed = self.frame_count - start_f
                speed = dist / frames_elapsed if frames_elapsed > 0 else 0

                if speed > 1.0:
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

            if best_iou > 0.3 and best_tid in moving_track_ids:
                continue

            filtered_boxes.append(box)
            filtered_masks.append(masks[i])
            filtered_class_ids.append(class_ids[i])

        boxes = filtered_boxes
        masks = filtered_masks
        class_ids = filtered_class_ids

        vmask = self._build_vehicle_mask(frame.shape, boxes, masks)

        small = medium = large = 0
        for seg in masks:
            if seg is None or len(seg) == 0:
                continue
            area = cv2.contourArea(seg.astype(np.float32))
            if   area < 2000: small  += 1
            elif area < 8000: medium += 1
            else:             large  += 1

        if self.frame_count % self.pack_interval == 1 or self.cached_metrics is None:
            _, safe_v = self._clean_vacant(vmask)

            vacant_slots: list[tuple[np.ndarray, int]] = []
            for roi in self.roi_pts_list:
                vacant_slots.extend(self.packer.pack(safe_v, roi, vmask))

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

            self.cached_vacant_slots = vacant_slots
            self.cached_metrics = stats
        else:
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

    # ── save JSON metrics ─────────────────────────────────────────────────
    def save_metrics(self, filename: str = "metrics.json"):
        out = self.output_dir / filename
        with open(out, "w") as f:
            json.dump(self.metrics_log, f, indent=2)
        print(f"[INFO] Metrics saved → {out}")

    # ── image mode ───────────────────────────────────────────────────────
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

    # ── video / live CCTV mode ────────────────────────────────────────────
    def run_video(self, source, interactive: bool = True,
                  auto_bbox: bool = False):
        """
        Main video processing loop.

        Parameters
        ----------
        source      : video file path or camera index
        interactive : if True, use manual ROI + manual car size (original)
        auto_bbox   : if True, use manual ROI + AUTOMATIC car size (NEW)
                      overrides interactive for the car-size step only
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")

        print("[INFO] Initializing video and skipping warmup frames...")
        for _ in range(30):
            cap.read()

        ret, first = cap.read()

        if not ret or first is None:
            cap.release()
            raise RuntimeError("Could not read a valid frame from the video source.")

        # ── Setup phase ───────────────────────────────────────────────
        if auto_bbox:
            # NEW: ROI selection (interactive) + auto car size capture
            self.setup_auto_bbox(first)
        elif interactive:
            # Original: ROI selection + manual car size bounding box
            self.setup_interactive(first)
        else:
            # Headless: full-frame ROI + default car size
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
            vw   = cv2.VideoWriter(out_v,
                                   cv2.VideoWriter_fourcc(*"mp4v"),
                                   fps, (fw, fh))
            print(f"[INFO] Writing output video → {out_v} at {fps} FPS")

        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # rewind to start
        frame_idx = 0
        t0 = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # process_frame handles both auto_bbox phase and normal phase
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
                phase = stats.get("phase", "detection")
                if phase == "auto_bbox_capture":
                    print(f"[INFO] Frame {frame_idx}  FPS={fps_cur:.1f}  "
                          f"Phase=WAITING FOR CAR  "
                          f"{self._auto_bbox_capturer.progress}")
                else:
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
        description="Smart Parking Detection — YOLOv8-Seg + ByteTrack")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image",   type=str, help="Path to input image")
    src.add_argument("--video",   type=str, help="Path to video file")
    src.add_argument("--source",  type=int, help="Camera index (0 = webcam)")
    ap.add_argument("--model",    type=str, default="best.pt",
                    help="YOLO model weights (default: best.pt)")
    ap.add_argument("--output",   type=str, default="output",
                    help="Output directory (default: output/)")
    ap.add_argument("--no-gui",   action="store_true",
                    help="Suppress all OpenCV windows (API/headless mode)")
    ap.add_argument("--augment-weather", action="store_true",
                    help="Apply sharpening pre-process (improves foggy/night frames)")
    ap.add_argument("--auto",     action="store_true",
                    help="Skip interactive setup and use full-frame ROI + default size")
    ap.add_argument("--auto-bbox", action="store_true",
                    help="NEW: Select ROI manually, then auto-detect car size "
                         "from the first fully-visible incoming car")
    args = ap.parse_args()

    system = ParkingSystem(
        model_path      = args.model,
        output_dir      = args.output,
        save_video      = True,
        api_mode        = args.no_gui,
        augment_weather = args.augment_weather,
    )

    if args.image:
        # Auto-bbox doesn't apply to single images (no incoming car to watch)
        interactive = not args.auto
        system.run_image(args.image, interactive=interactive)
    else:
        src_input = args.video if args.video else args.source
        interactive = not args.auto and not args.auto_bbox
        system.run_video(src_input,
                         interactive=interactive,
                         auto_bbox=args.auto_bbox)


if __name__ == "__main__":
    main()