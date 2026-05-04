import os, shutil
from pathlib import Path

src = Path(r"C:\Users\ram\Downloads\pklot_seg_fast\test")
img_dir = src / "images"
lbl_dir = src / "labels"
img_dir.mkdir(exist_ok=True)
lbl_dir.mkdir(exist_ok=True)

moved_imgs = 0
moved_lbls = 0

for f in list(src.iterdir()):
    if f.is_file():
        if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            shutil.move(str(f), img_dir / f.name)
            moved_imgs += 1
        elif f.suffix == ".txt" and f.name != "classes.txt":
            shutil.move(str(f), lbl_dir / f.name)
            moved_lbls += 1

print(f"Moved {moved_imgs} images  →  test/images/")
print(f"Moved {moved_lbls} labels  →  test/labels/")

# Verify pairing
imgs = {f.stem for f in img_dir.iterdir()}
lbls = {f.stem for f in lbl_dir.iterdir()}
paired   = imgs & lbls
unpaired = imgs - lbls
print(f"\nPaired  (image + label): {len(paired)}")
print(f"Missing label for image: {len(unpaired)}")
if unpaired:
    print("  →", list(unpaired)[:5])