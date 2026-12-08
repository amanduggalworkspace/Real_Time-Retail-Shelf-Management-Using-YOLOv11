
from ultralytics import YOLO

# Load YOLO11 Nano model
model = YOLO("yolo11n.pt")

# Train on Empty Shelf Dataset using CPU
results = model.train(
    data="dataset/raw/empty_shelf/data.yaml",
    epochs=100,
    imgsz=640,
    batch=4,
    optimizer="AdamW",
    device="cpu",
    workers=2,
    project="runs/empty_shelf",
    name="yolo11n_training",
    patience=20,
    plots=True,
    save=True
)

print("Training completed!")
print("Best model: runs/empty_shelf/yolo11n_training/weights/best.pt")
