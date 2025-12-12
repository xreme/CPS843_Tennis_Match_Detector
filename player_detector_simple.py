from ultralytics import YOLO
import torch
import os

def run_player_detector():

    model = None

    if(torch.xpu.is_available()):
        # export model to open format
        ov_model_dir = "yolo12n_openvino_model"
        if not os.path.exists(ov_model_dir):
            model = YOLO("yolo12n.pt")
            model.export(format="openvino")
            print("OpenVINO export complete.")
        model = YOLO(ov_model_dir)
    else:
        model = YOLO("yolo12n.pt")
        print("Using default model.")


    results = model.predict(
        source="input_videos/sample1.mp4",
        save=True,
        format="mp4",
    )

