
from pathlib import Path
from collections import Counter

# CHANGE THIS to the actual CricShot10k dataset folder
DATASET_ROOT = Path("/Users/m5/Desktop/Sports Ai/train-sports-model/Batting _/CricShot10k")

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

if not DATASET_ROOT.exists():
    print(f"ERROR: Dataset folder not found: {DATASET_ROOT.resolve()}")
    print("Update DATASET_ROOT with your actual dataset path.")
    raise SystemExit(1)

videos = [
    p for p in DATASET_ROOT.rglob("*")
    if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
]

print("\nDATASET ROOT:", DATASET_ROOT.resolve())
print("TOTAL VIDEO FILES:", len(videos))

# Count videos by their immediate parent folder
counts = Counter(p.parent.name for p in videos)

print("\nVIDEO COUNTS BY FOLDER:")
for folder, count in sorted(counts.items()):
    print(f"{folder}: {count}")

print("\nSAMPLE VIDEO PATHS:")
for video in videos[:20]:
    print(video)

print("\nTOTAL FOLDERS:", sum(1 for p in DATASET_ROOT.rglob("*") if p.is_dir()))
