import os
import json
import numpy as np
import cv2
from pathlib import Path
import time
from collections import defaultdict

# Import the core system
from main_with_video_occlusion import ParkingSystem

def evaluate_system():
    test_dir = Path("test")
    coco_path = test_dir / "_annotations.coco.json"
    
    if not coco_path.exists():
        print(f"Error: COCO annotations not found at {coco_path}")
        return

    print("Loading Ground Truth Dataset...")
    with open(coco_path, "r") as f:
        coco_data = json.load(f)

    # Parse what category IDs belong to what
    # Common Roboflow PKLot categories: 'space-empty' and 'space-occupied'
    cat_id_to_name = {c["id"]: c["name"].lower() for c in coco_data["categories"]}
    
    print(f"Categories found: {cat_id_to_name}")
    
    # Group annotations by image_id
    img_id_to_gt = defaultdict(lambda: {"vehicles": 0, "vacant": 0})
    for ann in coco_data["annotations"]:
        cat_name = cat_id_to_name.get(ann["category_id"], "")
        
        # Adjusting heuristics based on expected PKLot categories
        if "empty" in cat_name or "vacant" in cat_name:
            img_id_to_gt[ann["image_id"]]["vacant"] += 1
        elif "occupied" in cat_name or "vehicle" in cat_name or "car" in cat_name:
            img_id_to_gt[ann["image_id"]]["vehicles"] += 1
        else:
            # If categories are just "car", it will match the second elif.
            # If standard coco, vehicles might just be category 'car'
            pass

    # Map image IDs to filenames
    images = coco_data["images"]
    
    print(f"Loaded {len(images)} images for testing.")

    # Initialize System
    print("Initializing Parking System (this may take a few seconds)...")
    system = ParkingSystem(
        model_path="best.pt",
        output_dir="output_eval",
        save_video=False,
        api_mode=True,         # Headless mode
        augment_weather=False  # Keep it standard
    )

    results = []
    
    start_time = time.time()
    
    # Evaluate all images found
    # images = images[:20] 
    
    for i, img_info in enumerate(images):
        img_id = img_info["id"]
        # Some COCO formats include the folder in the file_name, some don't.
        # Clean the filename just in case
        filename = os.path.basename(img_info["file_name"])
        
        img_path = test_dir / filename
        if not img_path.exists():
            img_path = test_dir / "images" / filename
            if not img_path.exists():
                continue
            
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        # The system needs 'setup_auto' called once per new video stream
        system.setup_auto(img)
        
        # HACK: Speed up the VacancyPacker specifically for full-frame evaluation
        system.packer.step = 15
        
        # Reset internal tracker and caches to ensure a clean slate for independent images
        system._init_tracker()
        system.track_centers.clear()
        system.frame_count = 0
        system.cached_metrics = None
        system.cached_vacant_slots = []
        
        annotated, stats = system.process_frame(img)
        
        pred_vehicles = stats["total_vehicles"]
        pred_vacant = stats["vacant_slots"]
        
        gt = img_id_to_gt[img_id]
        gt_vehicles = gt["vehicles"]
        gt_vacant = gt["vacant"]
        
        result = {
            "file": filename,
            "pred_v": pred_vehicles,
            "pred_vac": pred_vacant,
            "gt_v": gt_vehicles,
            "gt_vac": gt_vacant,
            "err_v": abs(pred_vehicles - gt_vehicles),
            "err_vac": abs(pred_vacant - gt_vacant)
        }
        
        results.append(result)
        
        if (i + 1) % 5 == 0:
            print(f"Processed {i + 1}/{len(images)} images...")

    elapsed = time.time() - start_time
    
    if not results:
        print("No results could be processed.")
        return
        
    # Calculate Mean Absolute Errors
    mae_v = np.mean([r["err_v"] for r in results])
    mae_vac = np.mean([r["err_vac"] for r in results])
    
    # Calculate simple Accuracy %
    # Total potential error vs total count
    total_gt_v = sum(r["gt_v"] for r in results)
    total_gt_vac = sum(r["gt_vac"] for r in results)
    
    total_err_v = sum(r["err_v"] for r in results)
    total_err_vac = sum(r["err_vac"] for r in results)
    
    acc_v = max(0, 100 * (1 - (total_err_v / total_gt_v))) if total_gt_v > 0 else 0.0
    acc_vac = max(0, 100 * (1 - (total_err_vac / total_gt_vac))) if total_gt_vac > 0 else 0.0
    
    print("\n" + "="*50)
    print(" SYSTEM ACCURACY EVALUATION RESULTS")
    print("="*50)
    print(f"Total Test Images : {len(results)}")
    print(f"Time Elapsed      : {elapsed:.2f} seconds ({elapsed/len(results):.3f}s / frame)")
    print("-" * 50)
    print(f"Vehicle Count - Mean Absolute Error (MAE): {mae_v:.2f} vehicles/frame")
    print(f"Vehicle Count - Total Error vs GT: {total_err_v} / {total_gt_v}")
    print(f"Vehicle Count - Accuracy: {acc_v:.2f}%")
    print("-" * 50)
    print(f"Vacant Slot Count - Mean Absolute Error (MAE): {mae_vac:.2f} slots/frame")
    print(f"Vacant Slot Count - Total Error vs GT: {total_err_vac} / {total_gt_vac}")
    print(f"Vacant Slot Count - Accuracy: {acc_vac:.2f}%")
    print("="*50)
    
    # Save the deep results for debug tracking
    out_file = "evaluation_report.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"Detailed frame-by-frame reports saved to {out_file}.")

if __name__ == '__main__':
    evaluate_system()
