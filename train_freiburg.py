
from ultralytics import YOLO

# YOLO11 classification model
model = YOLO("yolo11n-cls.pt")

# Train on Freiburg dataset
results = model.train(
    data="dataset/processed/freiburg_cls",
    epochs=50,
    imgsz=224,
    batch=16,
    device="cpu",
    workers=2,
    project="runs/freiburg",
    name="yolo11_classification",
    patience=10,
    plots=True,
    save=True
)

print("Freiburg Classification Training Completed!")
print("Best model: runs/freiburg/yolo11_classification/weights/best.pt")
