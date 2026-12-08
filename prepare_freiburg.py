
from pathlib import Path
from collections import defaultdict
import random
import shutil

# Dataset paths
ROOT = Path(r"C:\Users\ASUS\Desktop\shelf\freiburg_groceries_dataset-master")
PROJECT = Path(__file__).parent
OUTPUT = PROJECT / "dataset" / "processed" / "freiburg_cls"

random.seed(42)

# Read class mapping
class_map = {}
for line in (ROOT / "classid.txt").read_text().splitlines():
    parts = line.split()
    if len(parts) >= 2:
        class_map[int(parts[-1])] = parts[0]

def read_split(filename):
    records = {}
    for line in (ROOT / "splits" / filename).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            image_path, class_id = parts[0], int(parts[1])
            records[image_path] = class_id
    return records

train_records = read_split("train1.txt")
test_records = read_split("test1.txt")

# Check overlap
overlap = set(train_records) & set(test_records)
if overlap:
    raise ValueError(f"Train-test overlap found: {len(overlap)}")

# Group training images by class
groups = defaultdict(list)
for image_path, class_id in train_records.items():
    groups[class_id].append(image_path)

# Create folders and copy images
for split in ["train", "val", "test"]:
    for class_name in class_map.values():
        (OUTPUT / split / class_name).mkdir(parents=True, exist_ok=True)

# Make an 80:20 train-validation split
for class_id, image_paths in groups.items():
    random.shuffle(image_paths)
    cut = int(len(image_paths) * 0.8)

    for split, paths in [
        ("train", image_paths[:cut]),
        ("val", image_paths[cut:])
    ]:
        for image_path in paths:
            source = ROOT / "images" / image_path
            destination = OUTPUT / split / class_map[class_id] / source.name
            if not source.exists():
                raise FileNotFoundError(source)
            shutil.copy2(source, destination)

# Copy independent test images
for image_path, class_id in test_records.items():
    source = ROOT / "images" / image_path
    destination = OUTPUT / "test" / class_map[class_id] / source.name
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy2(source, destination)

print("Freiburg classification dataset prepared successfully!")
for split in ["train", "val", "test"]:
    count = sum(1 for p in (OUTPUT / split).rglob("*") if p.is_file())
    print(f"{split}: {count} images")

print("Classes:", len(class_map))
print("Output:", OUTPUT)
