
from ultralytics import YOLO

# Load pretrained YOLO11 detection model
model = YOLO("yolo11n.pt")

# Train Empty Shelf Detection model
results = model.train(
    data="dataset/raw/empty_shelf/data.yaml",
    epochs=50,
    imgsz=640,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/empty_shelf",
    name="yolo11n_detection",
    patience=10,
    plots=True,
    save=True
)

print("Empty Shelf Detection Training Completed!")
print("Best model: runs/empty_shelf/yolo11n_detection/weights/best.pt")
