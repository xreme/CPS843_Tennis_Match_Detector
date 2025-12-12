from ultralytics import YOLO
import torch
import os
import csv

def load_model():
    # Check if XPU is available
    if(torch.xpu.is_available()):
        # export model to open format
        ov_model_dir = "yolo12n_openvino_model"
        if not os.path.exists(ov_model_dir):
            model = YOLO("yolo12n.pt")
            model.export(format="openvino")
            print("OpenVINO export complete.")
        model = YOLO(ov_model_dir)
    else:
        model = YOLO("yolo11n.pt")
        print("Using default model.")

    return model

def save_results(track_results):
    tracking_data = {}
    frame_index = 0
    for frame in track_results:
        current_frame_data = {}
        if frame.boxes is not None and frame.boxes.id is not None:
            normalized_boxes = frame.boxes.xyxy.tolist()

            track_ids = frame.boxes.id.tolist()

            for i, track_id_fl in enumerate(track_ids):
                track_id = int(track_id_fl)
                coords = normalized_boxes[i]
                current_frame_data[track_id] = tuple(coords)

        tracking_data[frame_index] = current_frame_data
        frame_index += 1
    return tracking_data

def export_tracking_data_to_csv(tracking_data, output_filename):
    
    fieldnames = [
        'frame_index', 
        'track_id', 
        'x1_normalized', 
        'y1_normalized', 
        'x2_normalized', 
        'y2_normalized'
    ]
    
    data_for_csv = []
    
    for frame_idx, frame_data in tracking_data.items():
        for track_id, coords in frame_data.items():
            row = {
                'frame_index': frame_idx,
                'track_id': track_id,
                'x1_normalized': coords[0],
                'y1_normalized': coords[1],
                'x2_normalized': coords[2],
                'y2_normalized': coords[3]
            }
            data_for_csv.append(row)

    try:
        with open(output_filename, 'w', newline='') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data_for_csv)
            
        print(f"Successfully exported data to: {os.path.abspath(output_filename)}")

    except IOError:
        print(f"Error: Could not write to file {output_filename}")
    
def run_player_detector():
    model = load_model()

    track_results = model.track(
        source="input_videos/sample1.mp4",
        classes=[0, 32],  # person and sports ball
        save=True,
        format="mp4",
    )
    tracking_data = save_results(track_results)
    export_tracking_data_to_csv(tracking_data, "tracking_output.csv")


if __name__ == '__main__':
    run_player_detector()