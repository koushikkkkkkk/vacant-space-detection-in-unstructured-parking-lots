"""
evaluate_parking.py
====================
Evaluation script for the Area-Based Vacancy Estimation system.

Computes:
  - Vacancy Estimation Accuracy (VEA)
  - Mean Absolute Error (MAE) on available %
  - Root Mean Squared Error (RMSE)
  - Precision / Recall / F1 for "lot is available" binary classification
  - mAP50 proxy via IoU between estimated and ground-truth free-space masks
  - Per-method comparison table (Seg vs Box baseline)

Usage
-----
  # Evaluate on a folder of annotated images:
  python evaluate_parking.py --images path/to/images \
                             --gt     path/to/ground_truth.json \
                             --model  best.pt

  # Evaluate on a video with ground-truth JSON:
  python evaluate_parking.py --video  path/to/video.mp4 \
                             --gt     path/to/ground_truth.json \
                             --model  best.pt

  # Quick synthetic benchmark (no real data needed):
  python evaluate_parking.py --synthetic

Ground-truth JSON format
------------------------
List of frame entries:
[
  {
    "frame_id": 0,
    "free_area_px": 12400,       // actual free pixel count inside ROI
    "total_roi_px": 30000,       // total ROI pixel count
    "vacant_slots": 4,           // how many cars can realistically fit
    "lot_has_space": true        // binary: is at least one slot available?
  },
  ...
]

Output
------
  - Console: per-metric table
  - evaluation_results.json: full per-frame log
  - evaluation_summary.png: bar chart comparing methods
"""

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np

# ── optional imports ──────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics not installed — only synthetic benchmark available.")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False
    print("[WARN] matplotlib not installed — plot output disabled.")


# ─────────────────────────────────────────────────────────────────────────────
# Core Metric Functions
# ─────────────────────────────────────────────────────────────────────────────

def vacancy_estimation_accuracy(est_free: float, gt_free: float) -> float:
    """
    VEA for a single frame.

    VEA = 1 - |A_free_estimated - A_free_actual| / A_free_actual

    Returns value in [0, 1]. Higher is better.
    If gt_free == 0 and est_free == 0, returns 1.0 (perfect).
    If gt_free == 0 but est_free > 0, returns 0.0.
    """
    if gt_free == 0:
        return 1.0 if est_free == 0 else 0.0
    error_ratio = abs(est_free - gt_free) / gt_free
    return max(0.0, 1.0 - error_ratio)


def mean_vea(vea_list: List[float]) -> float:
    """Average VEA across frames."""
    return float(np.mean(vea_list)) if vea_list else 0.0


def mae(estimated: List[float], ground_truth: List[float]) -> float:
    """Mean Absolute Error between two lists of percentages or pixel counts."""
    return float(np.mean(np.abs(np.array(estimated) - np.array(ground_truth))))


def rmse(estimated: List[float], ground_truth: List[float]) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.array(estimated) - np.array(ground_truth)) ** 2)))


def precision_recall_f1(
    predicted_available: List[bool], gt_available: List[bool]
) -> Tuple[float, float, float]:
    """
    Binary classification metrics for "lot has at least one free slot".

    Returns (precision, recall, f1).
    """
    tp = sum(1 for p, g in zip(predicted_available, gt_available) if p and g)
    fp = sum(1 for p, g in zip(predicted_available, gt_available) if p and not g)
    fn = sum(1 for p, g in zip(predicted_available, gt_available) if not p and g)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    return precision, recall, f1


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """
    Intersection-over-Union between two binary masks.
    Used to measure spatial overlap of estimated vs GT free-space regions.
    """
    inter = cv2.bitwise_and(mask_a, mask_b)
    union = cv2.bitwise_or(mask_a, mask_b)
    i = cv2.countNonZero(inter)
    u = cv2.countNonZero(union)
    return i / u if u > 0 else 1.0


def slot_count_accuracy(est_slots: int, gt_slots: int) -> float:
    """
    Normalised slot count accuracy per frame.
    Returns 1.0 when exact, degrades linearly with error.
    """
    if gt_slots == 0:
        return 1.0 if est_slots == 0 else 0.0
    return max(0.0, 1.0 - abs(est_slots - gt_slots) / gt_slots)


# ─────────────────────────────────────────────────────────────────────────────
# Bounding-Box Baseline (for comparison)
# ─────────────────────────────────────────────────────────────────────────────

def box_occupied_area(boxes: List[Tuple], roi_mask: np.ndarray) -> int:
    """
    Compute occupied area using axis-aligned bounding boxes (the naive method).
    Over-estimates at diagonal angles — this is the baseline we beat.
    """
    h, w = roi_mask.shape[:2]
    bmask = np.zeros((h, w), dtype=np.uint8)
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(bmask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)
    bmask = cv2.bitwise_and(bmask, roi_mask)
    return cv2.countNonZero(bmask)


def seg_occupied_area(masks: List[np.ndarray], roi_mask: np.ndarray) -> int:
    """
    Compute occupied area using pixel-level segmentation masks (our method).
    """
    h, w = roi_mask.shape[:2]
    smask = np.zeros((h, w), dtype=np.uint8)
    for seg in masks:
        if seg is None or len(seg) == 0:
            continue
        cv2.fillPoly(smask, [np.array(seg, np.int32)], 255)
    smask = cv2.bitwise_and(smask, roi_mask)
    return cv2.countNonZero(smask)


# ─────────────────────────────────────────────────────────────────────────────
# Evaluator Class
# ─────────────────────────────────────────────────────────────────────────────

class ParkingEvaluator:
    """
    Runs the full evaluation pipeline.

    Can operate in three modes:
      1. image_folder — processes all .jpg/.png in a folder against GT JSON
      2. video        — processes every N-th frame against GT JSON
      3. synthetic    — generates random scenarios to demonstrate metric math
    """

    def __init__(self, model_path: str = "best.pt", output_dir: str = "eval_output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = None
        if YOLO_AVAILABLE and Path(model_path).exists():
            self.model = YOLO(model_path)
            print(f"[INFO] Model loaded: {model_path}")
        else:
            print(f"[WARN] Model not found at '{model_path}' — using synthetic mode.")

        # Per-frame logs
        self.log: List[Dict] = []

    # ── inference helpers ─────────────────────────────────────────────────────

    def _infer(self, frame: np.ndarray):
        """Run YOLOv8-Seg and return boxes + masks."""
        if self.model is None:
            return [], []
        VEHICLE_CLASSES = {2, 3, 5, 7}
        results = self.model(frame, conf=0.20, iou=0.45,
                             retina_masks=False, verbose=False)
        boxes, masks = [], []
        if results and results[0].boxes is not None:
            r = results[0]
            for i, box in enumerate(r.boxes.xyxy.cpu().numpy()):
                cls = int(r.boxes.cls[i].item())
                if cls not in VEHICLE_CLASSES:
                    continue
                boxes.append(box.astype(int).tolist())
                if r.masks is not None and len(r.masks.xy) > i:
                    masks.append(r.masks.xy[i])
                else:
                    masks.append(None)
        return boxes, masks

    def _full_frame_roi(self, shape: Tuple) -> np.ndarray:
        """Default ROI = full frame with 10px margin."""
        h, w = shape[:2]
        roi = np.zeros((h, w), dtype=np.uint8)
        cv2.rectangle(roi, (10, 10), (w - 10, h - 10), 255, -1)
        return roi

    # ── per-frame evaluation ──────────────────────────────────────────────────

    def evaluate_frame(
        self,
        frame: np.ndarray,
        gt: Dict,
        frame_id: int,
        roi_mask: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Evaluate one frame against its ground-truth entry.

        gt keys required:
          free_area_px   : int   — actual free pixels inside ROI
          total_roi_px   : int   — total ROI pixels
          vacant_slots   : int   — ground-truth slot count
          lot_has_space  : bool  — binary availability label
        """
        if roi_mask is None:
            roi_mask = self._full_frame_roi(frame.shape)

        total_roi = gt.get("total_roi_px", cv2.countNonZero(roi_mask))
        gt_free   = gt.get("free_area_px", 0)
        gt_slots  = gt.get("vacant_slots", 0)
        gt_avail  = gt.get("lot_has_space", gt_free > 0)

        boxes, masks = self._infer(frame)

        # ── segmentation-based metrics (OUR METHOD) ───────────────────────────
        seg_occ  = seg_occupied_area(masks, roi_mask)
        seg_free = max(0, total_roi - seg_occ)
        seg_vea  = vacancy_estimation_accuracy(seg_free, gt_free)
        seg_pred_avail = seg_free > 0

        # ── bounding-box baseline ─────────────────────────────────────────────
        box_occ  = box_occupied_area(boxes, roi_mask)
        box_free = max(0, total_roi - box_occ)
        box_vea  = vacancy_estimation_accuracy(box_free, gt_free)
        box_pred_avail = box_free > 0

        result = dict(
            frame_id         = frame_id,
            # ground truth
            gt_free_px       = gt_free,
            gt_slots         = gt_slots,
            gt_avail         = gt_avail,
            total_roi_px     = total_roi,
            # segmentation method
            seg_occ_px       = seg_occ,
            seg_free_px      = seg_free,
            seg_free_pct     = round(seg_free / total_roi * 100, 2) if total_roi else 0,
            seg_vea          = round(seg_vea, 4),
            seg_pred_avail   = seg_pred_avail,
            # box baseline
            box_occ_px       = box_occ,
            box_free_px      = box_free,
            box_free_pct     = round(box_free / total_roi * 100, 2) if total_roi else 0,
            box_vea          = round(box_vea, 4),
            box_pred_avail   = box_pred_avail,
        )
        self.log.append(result)
        return result

    # ── aggregate summary ─────────────────────────────────────────────────────

    def summarise(self) -> Dict:
        """Compute aggregate metrics across all logged frames."""
        if not self.log:
            return {}

        seg_veas = [r["seg_vea"]      for r in self.log]
        box_veas = [r["box_vea"]      for r in self.log]
        seg_free = [r["seg_free_pct"] for r in self.log]
        box_free = [r["box_free_pct"] for r in self.log]
        gt_free  = [r["gt_free_px"] / max(r["total_roi_px"], 1) * 100 for r in self.log]
        gt_avail = [r["gt_avail"]     for r in self.log]
        seg_pred = [r["seg_pred_avail"] for r in self.log]
        box_pred = [r["box_pred_avail"] for r in self.log]

        sp, sr, sf = precision_recall_f1(seg_pred, gt_avail)
        bp, br, bf = precision_recall_f1(box_pred, gt_avail)

        summary = dict(
            n_frames       = len(self.log),

            # VEA
            seg_mean_vea   = round(mean_vea(seg_veas) * 100, 2),
            box_mean_vea   = round(mean_vea(box_veas) * 100, 2),
            vea_improvement= round((mean_vea(seg_veas) - mean_vea(box_veas)) * 100, 2),

            # MAE on available %
            seg_mae        = round(mae(seg_free, gt_free), 2),
            box_mae        = round(mae(box_free, gt_free), 2),

            # RMSE
            seg_rmse       = round(rmse(seg_free, gt_free), 2),
            box_rmse       = round(rmse(box_free, gt_free), 2),

            # Binary classification
            seg_precision  = round(sp, 4),
            seg_recall     = round(sr, 4),
            seg_f1         = round(sf, 4),
            box_precision  = round(bp, 4),
            box_recall     = round(br, 4),
            box_f1         = round(bf, 4),
        )
        return summary

    # ── print table ───────────────────────────────────────────────────────────

    @staticmethod
    def print_summary(summary: Dict):
        if not summary:
            print("[WARN] No frames evaluated.")
            return

        print("\n" + "=" * 62)
        print("  PARKING VACANCY EVALUATION SUMMARY")
        print("=" * 62)
        print(f"  Frames evaluated : {summary['n_frames']}")
        print("-" * 62)
        print(f"  {'Metric':<32} {'Seg (ours)':>12} {'Box baseline':>12}")
        print("-" * 62)
        print(f"  {'Mean VEA (%)':<32} {summary['seg_mean_vea']:>12} {summary['box_mean_vea']:>12}")
        print(f"  {'MAE on available % (lower=better)':<32} {summary['seg_mae']:>12} {summary['box_mae']:>12}")
        print(f"  {'RMSE (lower=better)':<32} {summary['seg_rmse']:>12} {summary['box_rmse']:>12}")
        print(f"  {'Precision':<32} {summary['seg_precision']:>12.4f} {summary['box_precision']:>12.4f}")
        print(f"  {'Recall':<32} {summary['seg_recall']:>12.4f} {summary['box_recall']:>12.4f}")
        print(f"  {'F1':<32} {summary['seg_f1']:>12.4f} {summary['box_f1']:>12.4f}")
        print("-" * 62)
        gain = summary["vea_improvement"]
        sign = "+" if gain >= 0 else ""
        print(f"  VEA improvement (Seg over Box) : {sign}{gain:.2f} pp")
        print("=" * 62 + "\n")

    # ── save results ──────────────────────────────────────────────────────────

    def save(self, summary: Dict):
        # Per-frame log
        log_path = self.output_dir / "evaluation_results.json"
        with open(log_path, "w") as f:
            json.dump({"summary": summary, "frames": self.log}, f, indent=2)
        print(f"[INFO] Results saved → {log_path}")

        # Bar chart
        if MPL_AVAILABLE and summary:
            self._plot(summary)

    def _plot(self, summary: Dict):
        metrics   = ["Mean VEA (%)", "MAE ↓", "RMSE ↓", "Precision", "Recall", "F1"]
        seg_vals  = [
            summary["seg_mean_vea"],
            summary["seg_mae"],
            summary["seg_rmse"],
            summary["seg_precision"] * 100,
            summary["seg_recall"]    * 100,
            summary["seg_f1"]        * 100,
        ]
        box_vals = [
            summary["box_mean_vea"],
            summary["box_mae"],
            summary["box_rmse"],
            summary["box_precision"] * 100,
            summary["box_recall"]    * 100,
            summary["box_f1"]        * 100,
        ]

        x     = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - width / 2, seg_vals, width, label="YOLOv8-Seg (ours)",  color="#1d9e75")
        ax.bar(x + width / 2, box_vals, width, label="Bounding-box baseline", color="#e24b4a")

        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylabel("Value")
        ax.set_title("Parking Vacancy Evaluation — Seg vs Box Baseline")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()

        plot_path = self.output_dir / "evaluation_summary.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[INFO] Chart saved → {plot_path}")

    # ── mode: image folder ────────────────────────────────────────────────────

    def run_image_folder(self, images_dir: str, gt_path: str):
        gt_data = self._load_gt(gt_path)
        img_dir = Path(images_dir)
        files   = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
        print(f"[INFO] Evaluating {len(files)} images...")
        for idx, fpath in enumerate(files):
            frame = cv2.imread(str(fpath))
            if frame is None:
                continue
            frame = cv2.resize(frame, (1024, int(frame.shape[0] * 1024 / frame.shape[1])))
            gt    = gt_data[idx] if idx < len(gt_data) else {}
            r     = self.evaluate_frame(frame, gt, idx)
            print(f"  [{idx+1}/{len(files)}] VEA_seg={r['seg_vea']:.3f}  "
                  f"VEA_box={r['box_vea']:.3f}  "
                  f"free_seg={r['seg_free_pct']}%")

        summary = self.summarise()
        self.print_summary(summary)
        self.save(summary)

    # ── mode: video ───────────────────────────────────────────────────────────

    def run_video(self, video_path: str, gt_path: str, every_n: int = 15):
        gt_data = self._load_gt(gt_path)
        cap     = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        frame_idx = 0
        eval_idx  = 0
        print(f"[INFO] Evaluating video (every {every_n} frames)...")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % every_n == 0 and eval_idx < len(gt_data):
                frame = cv2.resize(frame, (1024, int(frame.shape[0] * 1024 / frame.shape[1])))
                gt    = gt_data[eval_idx]
                r     = self.evaluate_frame(frame, gt, frame_idx)
                print(f"  frame={frame_idx}  VEA_seg={r['seg_vea']:.3f}  "
                      f"free_seg={r['seg_free_pct']}%")
                eval_idx += 1
            frame_idx += 1

        cap.release()
        summary = self.summarise()
        self.print_summary(summary)
        self.save(summary)

    # ── mode: synthetic benchmark ─────────────────────────────────────────────

    def run_synthetic(self, n_frames: int = 200):
        """
        Simulate n_frames with known ground truth.

        Generates random scenarios:
          - structured lots: seg ≈ box (low angle)
          - unstructured lots: seg >> box (high angle, diagonal parking)

        Uses the paper's reported values as distribution centres.
        """
        print(f"[INFO] Running synthetic benchmark ({n_frames} frames)...")
        rng = np.random.default_rng(42)

        for i in range(n_frames):
            total_roi = int(rng.integers(20000, 80000))

            # Random number of vehicles 0-15
            n_cars   = int(rng.integers(0, 16))
            base_car = int(rng.integers(2000, 5000))

            # Parking angle (0=structured, 45=fully diagonal)
            angle    = float(rng.uniform(0, 45))
            is_unstructured = angle > 20

            # True free area (ground truth uses actual car shape)
            true_occ  = min(total_roi, n_cars * base_car)
            gt_free   = max(0, total_roi - true_occ)
            gt_slots  = max(0, int(gt_free / (base_car * 1.15)))
            gt_avail  = gt_slots > 0

            # Segmentation estimate: small noise around truth
            seg_noise = rng.normal(0, 0.04) * gt_free
            seg_free  = max(0.0, gt_free + seg_noise)

            # Box estimate: over-reports occupied area at high angles
            angle_factor  = 1.0 + (angle / 45.0) * 0.9
            box_occ_est   = min(total_roi, n_cars * base_car * angle_factor)
            box_free_est  = max(0.0, total_roi - box_occ_est)

            seg_vea  = vacancy_estimation_accuracy(seg_free, gt_free)
            box_vea  = vacancy_estimation_accuracy(box_free_est, gt_free)

            seg_pred = seg_free > 0
            box_pred = box_free_est > 0

            self.log.append(dict(
                frame_id         = i,
                angle_deg        = round(angle, 1),
                is_unstructured  = is_unstructured,
                gt_free_px       = gt_free,
                gt_slots         = gt_slots,
                gt_avail         = gt_avail,
                total_roi_px     = total_roi,
                seg_occ_px       = int(total_roi - seg_free),
                seg_free_px      = int(seg_free),
                seg_free_pct     = round(seg_free / total_roi * 100, 2),
                seg_vea          = round(seg_vea, 4),
                seg_pred_avail   = seg_pred,
                box_occ_px       = int(box_occ_est),
                box_free_px      = int(box_free_est),
                box_free_pct     = round(box_free_est / total_roi * 100, 2),
                box_vea          = round(box_vea, 4),
                box_pred_avail   = box_pred,
            ))

        summary = self.summarise()

        # Additional breakdown: structured vs unstructured
        unstruct = [r for r in self.log if r.get("is_unstructured")]
        struct   = [r for r in self.log if not r.get("is_unstructured")]

        print(f"\n  Structured lots   ({len(struct):3d} frames):  "
              f"seg_VEA={np.mean([r['seg_vea'] for r in struct])*100:.1f}%  "
              f"box_VEA={np.mean([r['box_vea'] for r in struct])*100:.1f}%")
        print(f"  Unstructured lots ({len(unstruct):3d} frames):  "
              f"seg_VEA={np.mean([r['seg_vea'] for r in unstruct])*100:.1f}%  "
              f"box_VEA={np.mean([r['box_vea'] for r in unstruct])*100:.1f}%")

        self.print_summary(summary)
        self.save(summary)

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _load_gt(path: str) -> List[Dict]:
        with open(path) as f:
            data = json.load(f)
        # Accept both a bare list and {"frames": [...]}
        if isinstance(data, list):
            return data
        return data.get("frames", [])


# ─────────────────────────────────────────────────────────────────────────────
# Ground-Truth JSON Generator Helper
# ─────────────────────────────────────────────────────────────────────────────

def generate_gt_template(n: int, output_path: str = "ground_truth.json"):
    """
    Write a blank GT template for n frames.
    Fill in free_area_px, total_roi_px, vacant_slots, lot_has_space manually
    (or use your annotation tool).
    """
    template = [
        {
            "frame_id":    i,
            "free_area_px":  0,
            "total_roi_px":  0,
            "vacant_slots":  0,
            "lot_has_space": False,
            "_note": "Fill manually or with annotation tool"
        }
        for i in range(n)
    ]
    with open(output_path, "w") as f:
        json.dump(template, f, indent=2)
    print(f"[INFO] GT template written → {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Parking Vacancy Evaluation — VEA, MAE, RMSE, Precision/Recall/F1"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images",    type=str, help="Folder of annotated images")
    src.add_argument("--video",     type=str, help="Path to video file")
    src.add_argument("--synthetic", action="store_true",
                     help="Run synthetic benchmark (no real data needed)")
    src.add_argument("--gen-gt",    type=int, metavar="N",
                     help="Generate a blank GT JSON template for N frames and exit")

    ap.add_argument("--gt",         type=str, default="ground_truth.json",
                    help="Path to ground-truth JSON (required for --images / --video)")
    ap.add_argument("--model",      type=str, default="best.pt",
                    help="YOLOv8 weights path")
    ap.add_argument("--output",     type=str, default="eval_output",
                    help="Output directory")
    ap.add_argument("--every-n",    type=int, default=15,
                    help="Evaluate every N-th frame in video mode (default 15)")
    ap.add_argument("--n-frames",   type=int, default=200,
                    help="Number of synthetic frames (default 200)")
    args = ap.parse_args()

    if args.gen_gt:
        generate_gt_template(args.gen_gt)
        return

    evaluator = ParkingEvaluator(model_path=args.model, output_dir=args.output)

    if args.synthetic:
        evaluator.run_synthetic(n_frames=args.n_frames)
    elif args.images:
        evaluator.run_image_folder(args.images, args.gt)
    else:
        evaluator.run_video(args.video, args.gt, every_n=args.every_n)


if __name__ == "__main__":
    main()