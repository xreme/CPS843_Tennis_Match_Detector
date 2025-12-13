from ultralytics import YOLO

class PlayerTracker:
    def __init__(self, model):
        self.model = YOLO(model)

    def track_frame(self, frame_img):
        # 1. Run the tracking model
        results = self.model.track(
            source=frame_img,
            classes=[0], # 0 means person class
            persist=True,
            verbose=False
        )[0]
        
        player_detections = {}

        if results.boxes is not None and results.boxes.id is not None:
            normalized_boxes = results.boxes.xyxyn.tolist()
            track_ids = results.boxes.id.tolist()
            
            for i, track_id_float in enumerate(track_ids):
                track_id = int(track_id_float)
                coords = normalized_boxes[i] 
                player_detections[f"player_{track_id}"] = tuple(coords) # Added prefix for clarity
                
        return player_detections, results