from ultralytics import YOLO

if __name__ == "__main__":
    # Load the PyTorch model
    model = YOLO("yolo12n.pt")
    model2 = YOLO("models/tennis_ball_best.pt")

    # Export to OpenVINO format
    model.export(format="openvino")
    model2.export(format = "openvino")

