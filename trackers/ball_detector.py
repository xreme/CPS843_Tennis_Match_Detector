from ultralytics import YOLO

class BallDetector:
    def __init__(self, model):
        self.model = YOLO(model)
        self.img_width = 1
        self.img_height = 1

    def set_image_dimensions(self, width, height):
        self.img_width = width
        self.img_height = height

    def detect_frame(self, frame):
        results = self.model.predict(frame, conf=0.15, verbose=False)[0] 
        ball_dict = {}

        for box in results.boxes:
            # Get pixel coordinates (x1, y1, x2, y2)
            x1, y1, x2, y2 = box.xyxy.tolist()[0]
            
            # Normalize the coordinates
            x1n = x1 / self.img_width
            y1n = y1 / self.img_height
            x2n = x2 / self.img_width
            y2n = y2 / self.img_height

            # Use a fixed ID (99) for the ball
            ball_dict[99] = (x1n, y1n, x2n, y2n) 
            
            break 
            
        return ball_dict, results 