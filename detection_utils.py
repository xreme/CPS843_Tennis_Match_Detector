import math 
import numpy as np
import cv2
import csv
import os

class DetectionUtils():
    def __init__(self):
        pass

    def euclidean_distance(self,pt1, pt2):
        return math.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)

    def isolate_players(self,player_detections, court_keypoints, top_count=1, bottom_count=1):
        top_court_points = [0, 4, 6, 1, 8, 12, 9]
        bottom_court_points = [10, 2, 5, 7, 3, 11, 13]

        def get_center(indices):
            xs = [court_keypoints[i*2] for i in indices]
            ys = [court_keypoints[i*2+1] for i in indices]
            return (np.mean(xs), np.mean(ys))
        
        player_data = []

        for pid, coords in player_detections.items():
            # Using feet (bottom-middle of box) for distance
            px = (coords[0] + coords[2]) / 2
            py = coords[3]
            
            dist_top = self.euclidean_distance((px, py), get_center(top_court_points))
            dist_bottom = self.euclidean_distance((px, py), get_center(bottom_court_points))
            
            player_data.append({
                'id': pid, 'coords': coords, 'px': px, 'py': py,
                'dist_top': dist_top, 'dist_bottom': dist_bottom
            })

        bottom_side_candidates = sorted(player_data, key=lambda x: x['dist_bottom'])
        final_p1s = bottom_side_candidates[:bottom_count]
        p1_ids = [p['id'] for p in final_p1s]
        top_side_candidates = [p for p in player_data if p['id'] not in p1_ids]
        top_side_candidates.sort(key=lambda x: x['dist_top'])
        final_p2s = top_side_candidates[:top_count]

        return {"Player 1": final_p1s, "Player 2": final_p2s}
    
    def validate_court_keypoints_geometry(self, pts):
        if pts is None or len(pts) < 28:
            return False

        get_pt = lambda i: (pts[i*2], pts[i*2+1])

        # Outer Bounds (Doubles Corners)
        tl_x, tl_y = get_pt(0) # Top-Left
        tr_x, tr_y = get_pt(1) # Top-Right
        bl_x, bl_y = get_pt(2) # Bottom-Left
        br_x, br_y = get_pt(3) # Bottom-Right

        # Define the bounding box of the outer court
        min_x = min(tl_x, bl_x)
        max_x = max(tr_x, br_x)
        min_y = min(tl_y, tr_y)
        max_y = max(bl_y, br_y)

        # --- BOUNDS CHECK FOR INTERNAL POINTS ---
        # Points to check: 10, 11 (Service Line) and 12, 13 (Center Line)
        internal_indices = [10, 11, 12, 13]
        
        for idx in internal_indices:
            ix, iy = get_pt(idx)
            # If any internal point is outside the 0,1,2,3 box, the detection is invalid
            if not (min_x <= ix <= max_x and min_y <= iy <= max_y):
                return False

        # --- PERSPECTIVE SANITY CHECK ---
        # The bottom (near side) must be wider than the top (far side)
        if (br_x - bl_x) <= (tr_x - tl_x):
            return False
            
        # --- MINIMUM AREA CHECK ---
        # Prevents the "chest cluster" bug
        if (max_y - min_y) < 0.15: # Court must take up at least 15% of vertical screen
            return False
        
        return True

    def draw_detections_on_frame(self, frame, player_results, ball_results, court_keypoints, speed=0, time_str="00:00"):
        h, w = frame.shape[:2]
        # --- Draw Court Points / Connecting Lines---
        if court_keypoints is not None and self.validate_court_keypoints_geometry(court_keypoints):
            pts = []
            for i in range(0, len(court_keypoints), 2):
                x_pixel = int(court_keypoints[i] * w)
                y_pixel = int(court_keypoints[i+1] * h)
                pts.append((x_pixel, y_pixel))

            court_lines = [
                (0, 2), (1, 3), (0, 1), (2, 3),     
                (4, 5), (6, 7), (8, 9),              
                (10, 11), (12, 13)                   
            ]
            for p1, p2 in court_lines:
                cv2.line(frame, pts[p1], pts[p2], (255, 255, 255), 3)

            for i, pt in enumerate(pts):
                cv2.circle(frame, pt, 4, (00, 0, 255), -1)
                cv2.putText(frame, str(i), (pt[0]+5, pt[1]-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # --- Draw Players ---
        for side_label, players in player_results.items():
            for p_data in players:
                coords = p_data['coords'] 
                
                x1, y1, x2, y2 = (
                    int(coords[0] * w), int(coords[1] * h), 
                    int(coords[2] * w), int(coords[3] * h)
                )

                color = (255, 0, 0) if "Player 1" in side_label else (0, 255, 255)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                display_label = "P1" if "Player 1" in side_label else "P2"
                cv2.putText(frame, display_label, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            

        # --- Draw Ball ---
        if ball_results.boxes is not None and len(ball_results.boxes) > 0:
            # We only draw the highest confidence ball detection (index 0)
            box = ball_results.boxes.xyxy.cpu().numpy().astype(int)[0]
            conf = ball_results.boxes.conf.cpu().numpy()[0]
            
            x1, y1, x2, y2 = box
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            radius = max(2, (x2 - x1) // 2)
            
            cv2.circle(frame, (center_x, center_y), radius, (0, 255, 0), 2)
            
            label = f"Ball Conf:{conf:.2f}"
            
            cv2.putText(
                frame, label, (x1, y1 - 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )


        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (350, 100), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Display Time and Speed
        cv2.putText(frame, f"TIME: {time_str}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        color = (0, 255, 0) if speed < 120 else (0, 0, 255)
        cv2.putText(frame, f"BALL SPEED: {speed:.1f} km/h", (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # --- Draw Ball (With Velocity Tail optional) ---
        if ball_results is not None and len(ball_results.boxes) > 0:
            box = ball_results.boxes.xyxy.cpu().numpy().astype(int)[0]
            cv2.circle(frame, ((box[0]+box[2])//2, (box[1]+box[3])//2), 5, (0, 255, 0), -1)
        return frame

