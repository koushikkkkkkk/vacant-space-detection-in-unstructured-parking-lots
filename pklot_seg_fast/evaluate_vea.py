import cv2, json, math, numpy as np
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt

# ── Cell 2: Load your trained model ──────────────────────────────────────────
model = YOLO('./pklot.pt')
print("Model loaded ✅")

# ── Cell 3: VEA core functions ────────────────────────────────────────────────
def compute_vea(est_free_px, gt_free_px):
    """
    VEA = 1 - |A_free_estimated - A_free_actual| / A_free_actual
    """
    if gt_free_px == 0:
        return 1.0 if est_free_px == 0 else 0.0
    return max(0.0, 1.0 - abs(est_free_px - gt_free_px) / gt_free_px)

def seg_free_area(result, roi_mask):
    """Free area using segmentation masks (our method)."""
    h, w = roi_mask.shape
    vmask = np.zeros((h, w), np.uint8)
    if result.masks is not None:
        for seg in result.masks.xy:
            if len(seg) > 0:
                cv2.fillPoly(vmask, [np.int32(seg)], 255)
    vmask = cv2.bitwise_and(vmask, roi_mask)
    occ   = cv2.countNonZero(vmask)
    total = cv2.countNonZero(roi_mask)
    return max(0, total - occ), total

def box_free_area(result, roi_mask):
    """Free area using bounding boxes (baseline — over-estimates occupied)."""
    h, w = roi_mask.shape
    bmask = np.zeros((h, w), np.uint8)
    if result.boxes is not None:
        for box in result.boxes.xyxy.cpu().numpy():
            x1,y1,x2,y2 = map(int, box)
            cv2.rectangle(bmask, (x1,y1), (x2,y2), 255, -1)
    bmask = cv2.bitwise_and(bmask, roi_mask)
    occ   = cv2.countNonZero(bmask)
    total = cv2.countNonZero(roi_mask)
    return max(0, total - occ), total

# ── Cell 4: Build ground-truth from YOLO label files ─────────────────────────
def gt_free_from_label(label_path, img_w, img_h):
    """
    Reads a YOLO segmentation .txt label and returns true free pixel count.
    """
    h, w = img_h, img_w
    roi  = np.ones((h, w), np.uint8) * 255   # full frame ROI
    gt_mask = np.zeros((h, w), np.uint8)

    label_path = Path(label_path)
    if not label_path.exists() or label_path.stat().st_size == 0:
        return cv2.countNonZero(roi), roi      # no cars → all free

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            coords = list(map(float, parts[1:]))
            pts = np.array(coords).reshape(-1, 2)
            pts[:, 0] *= w
            pts[:, 1] *= h
            cv2.fillPoly(gt_mask, [np.int32(pts)], 255)

    gt_mask = cv2.bitwise_and(gt_mask, roi)
    gt_occ  = cv2.countNonZero(gt_mask)
    gt_free = cv2.countNonZero(roi) - gt_occ
    return gt_free, roi

# ── Cell 5: Run VEA evaluation on test set ────────────────────────────────────
TEST_IMG_DIR = Path('./test/images')
TEST_LBL_DIR = Path('./test/labels')

VEHICLE_CLASSES = {0}   # custom class id for car

seg_veas, box_veas = [], []
results_log = []

image_files = sorted(TEST_IMG_DIR.glob("*.jpg")) + sorted(TEST_IMG_DIR.glob("*.png"))
print(f"Evaluating {len(image_files)} test images...")

for idx, img_path in enumerate(image_files):
    img = cv2.imread(str(img_path))
    if img is None:
        continue
    img_h, img_w = img.shape[:2]

    # ground truth
    lbl_path = TEST_LBL_DIR / (img_path.stem + ".txt")
    gt_free, roi_mask = gt_free_from_label(lbl_path, img_w, img_h)

    # run model
    preds = model(img, conf=0.20, iou=0.45, verbose=False,
                  classes=list(VEHICLE_CLASSES))[0]

    # compute free areas
    seg_free, total = seg_free_area(preds, roi_mask)
    box_free, _     = box_free_area(preds, roi_mask)

    # compute VEA
    seg_vea = compute_vea(seg_free, gt_free)
    box_vea = compute_vea(box_free, gt_free)
    seg_veas.append(seg_vea)
    box_veas.append(box_vea)

    results_log.append({
        "image"       : img_path.name,
        "gt_free_px"  : int(gt_free),
        "seg_free_px" : int(seg_free),
        "box_free_px" : int(box_free),
        "total_px"    : int(total),
        "seg_vea"     : round(seg_vea, 4),
        "box_vea"     : round(box_vea, 4),
    })

    if (idx + 1) % 50 == 0:
        print(f"  [{idx+1}/{len(image_files)}]  "
              f"avg seg_VEA={np.mean(seg_veas)*100:.1f}%  "
              f"avg box_VEA={np.mean(box_veas)*100:.1f}%")

# ── Cell 6: Print final results ───────────────────────────────────────────────
if len(seg_veas) > 0:
    seg_mean = np.mean(seg_veas) * 100
    box_mean = np.mean(box_veas) * 100

    print("\n" + "="*50)
    print("  VACANCY ESTIMATION ACCURACY (VEA)")
    print("="*50)
    print(f"  Seg masks (our method) : {seg_mean:.2f}%")
    print(f"  Bounding boxes baseline: {box_mean:.2f}%")
    print(f"  Improvement            : +{seg_mean - box_mean:.2f} pp")
    print("="*50)

    # save log
    with open('./vea_results.json', 'w') as f:
        json.dump(results_log, f, indent=2)
    print("\nPer-image log saved → ./vea_results.json")

    # ── Cell 7: Plot VEA comparison ───────────────────────────────────────────────

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Bar chart
    axes[0].bar(['Seg (ours)', 'Box baseline'], [seg_mean, box_mean],
                color=['#1d9e75', '#e24b4a'], width=0.4)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel('VEA (%)')
    axes[0].set_title('Mean VEA — Seg vs Box')
    for i, v in enumerate([seg_mean, box_mean]):
        axes[0].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')

    # Distribution plot
    axes[1].hist([np.array(seg_veas)*100, np.array(box_veas)*100],
                 bins=20, label=['Seg (ours)', 'Box baseline'],
                 color=['#1d9e75', '#e24b4a'], alpha=0.7)
    axes[1].set_xlabel('VEA per image (%)')
    axes[1].set_ylabel('Count')
    axes[1].set_title('VEA Distribution')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig('./vea_comparison.png', dpi=150)
    print("Chart saved → ./vea_comparison.png")
else:
    print("No images were evaluated.")
