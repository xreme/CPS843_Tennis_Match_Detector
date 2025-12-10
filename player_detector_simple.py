from ultralytics import YOLO

# Load model
model = YOLO("yolo12n.pt")

# Prediction
results = model.predict(source="input_videos/sample1.mp4", save=True)