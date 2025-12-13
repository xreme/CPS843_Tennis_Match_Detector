from collections import deque
import numpy as np
import math
import cv2



class MatchAnalyst:
    def __init__(self, fps, court_corners_std = None):
        self.fps = fps
        self.last_ball_posf_meters = None
        self.ball_pos_buffer = deque(maxlen=15)

        self.court_width_m = 8.23
        self.court_length_m = 23.77

        self.found_court = False
        
        self.real_world_corners = np.array([
            [0, 0], [8.23, 0], [0, 23.77], [8.23, 23.77]
        ], dtype=np.float32)

        if court_corners_std is None:
            court_corners_std = [
                [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]
            ]
            print("Warning: No court corners provided, using default normalized corners.")
        else:
            self.found_court = True
            print("Court corners provided, initializing transformation matrix.")

        self.video_corners = np.array(court_corners_std, dtype=np.float32)
        self.transformation_matrix, _ = cv2.findHomography(self.video_corners, self.real_world_corners)
        
    def set_court_corners(self, court_corners):
        self.video_corners = np.array(court_corners, dtype=np.float32)
        self.transformation_matrix, _ = cv2.findHomography(self.video_corners, self.real_world_corners)
        print("Court corners updated, transformation matrix recalculated.")

    def transform_to_meters(self, pos_normalized):
        if pos_normalized is None or pos_normalized[0] == 0:
            return None
            
        point = np.array([[[pos_normalized[0], pos_normalized[1]]]], dtype=np.float32)
        # Apply the matrix transformation
        transformed_point = cv2.perspectiveTransform(point, self.transformation_matrix)
        return transformed_point[0][0] # Returns [x_meters, y_meters]    


    def distance(self,pt1, pt2):
        return math.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)
    
    def frame_to_time(self, frame_idx):
        total_seconds = frame_idx / self.fps
        minutes = int(total_seconds // 60)
        seconds = int(total_seconds % 60)
        return f"{minutes:02d}:{seconds:02d}"


    def calculate_advanced_ball_physics(self, current_pos_norm):
        current_pos_m = self.transform_to_meters(current_pos_norm)
        
        if current_pos_m is not None:
            self.ball_pos_buffer.append(current_pos_m)
        else:
            # Optional: Clear buffer if ball is lost for too long to avoid ghost speed
            self.ball_pos_buffer.clear() 
            return 0, 0, 0

        # We need at least 2 points to calculate a delta
        if len(self.ball_pos_buffer) < 2:
            return 0, 0, 0

        # Calculate average displacement over the window
        # We compare the current position to the oldest position in our 15-frame window
        first_pos = self.ball_pos_buffer[0]
        last_pos = self.ball_pos_buffer[-1]
        
        # Number of frames elapsed between these two samples
        frames_elapsed = len(self.ball_pos_buffer) - 1
        time_elapsed = frames_elapsed / self.fps
        
        # Total distance in meters
        dx = last_pos[0] - first_pos[0]
        dy = last_pos[1] - first_pos[1]
        
        # Velocity (meters / second)
        vx = dx / time_elapsed
        vy = dy / time_elapsed
        
        speed_ms = np.sqrt(vx**2 + vy**2)
        speed_kmh = speed_ms * 3.6
        
        return vx, vy, speed_kmh

    def get_shear_analysis(self):
        """For your report: Extracts the shear component from the matrix."""
        # The affine part of the matrix contains the shear
        # This is a simplification useful for a report
        h = self.transformation_matrix
        shear_x = h[0, 1] / h[0, 0]
        shear_y = h[1, 0] / h[1, 1]
        return shear_x, shear_y
