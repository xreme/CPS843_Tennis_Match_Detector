import torch
import torchvision.transforms as transforms
import cv2
from torchvision import models
import numpy as np

from detection_utils import DetectionUtils

class CourtLineDetector:
    def __init__(self, model_path):
        # Initialize model architecture
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 14 * 2)
        self.model.load_state_dict(torch.load(model_path, map_location="cpu"))
        self.model.eval()
        self.utils = DetectionUtils()
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def predict(self, image, prev_keypoints=None, threshold=0.05):
        img_height, img_width = image.shape[:2]
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb).unsqueeze(0)
        
        with torch.no_grad():
            outputs = self.model(image_tensor)
        
        # Keypoints come out in 0-224 scale from the model
        keypoints = outputs.squeeze().cpu().numpy()
        
        # Normalize to 0.0 - 1.0 range
        # Even indices (0, 2, 4...) are X, Odd (1, 3, 5...) are Y
        keypoints[::2] /= 224.0
        keypoints[1::2] /= 224.0

        if prev_keypoints is not None:
        # Calculate how much the keypoints moved on average
        # If they moved more than 5% of the screen (threshold), reject it
            dist = np.mean(np.abs(keypoints - prev_keypoints))
            if dist > threshold:
                return None  # Reject as "unstable/low confidence"
            
        if (self.utils.validate_court_keypoints_geometry(keypoints) == False):
            return None
        
        return keypoints

    def draw_keypoints(self, image, normalized_keypoints):
        img_height, img_width = image.shape[:2]
        
        for i in range(0, len(normalized_keypoints), 2):
            # Convert normalized back to pixels for drawing
            x = int(normalized_keypoints[i] * img_width)
            y = int(normalized_keypoints[i + 1] * img_height)
            
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(image, str(i//2), (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        return image