import csv
import math
import os
import cv2
from tqdm import tqdm
from platform import python_version
from MatchAnalyst import MatchAnalyst
from frame_reader import VideoFrameReader
from trackers.player_detector import PlayerTracker
from trackers.ball_detector import BallDetector
from trackers.court_line_detector import CourtLineDetector
from ultralytics import YOLO
import numpy as np

# import player_detector_simple

def euclidean_distance(pt1, pt2):
    return math.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)


def isolate_players(player_detections, court_keypoints, top_count=1, bottom_count=1):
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
        
        dist_top = euclidean_distance((px, py), get_center(top_court_points))
        dist_bottom = euclidean_distance((px, py), get_center(bottom_court_points))
        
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
    



def draw_detections_on_frame(frame, player_results, ball_results, court_keypoints, speed=0, time_str="00:00"):
    # --- Draw Court Points / Connecting Lines---
    if court_keypoints is not None:
        h, w = frame.shape[:2]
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


def export_tracking_data_to_csv(tracking_data, output_filename):
    fieldnames = [
        'frame_index', 'track_id', 'x1_normalized', 
        'y1_normalized', 'x2_normalized', 'y2_normalized'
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
            
        print(f"\nSuccessfully exported data to: {os.path.abspath(output_filename)}")

    except IOError:
        print(f"Error: Could not write to file {output_filename}")

def run_trackers():

    # --- Config ---
    video_path = "input_videos/sample2.mp4"

    #player_model_path = "yolo12n.pt"
    player_model_path = "yolo12n_openvino_model" # for intel GPU

    #ball_model_path = "models/tennis_ball_best.pt"
    ball_model_path = "models/tennis_ball_best_openvino_model" # for intel GPU

    court_detector = CourtLineDetector("models/keypoints_model_50.pth")

    output_filename = "combined_tracking_data_output.csv"
    ball_csv_path = "ball_tracking_data.csv"
    output_csv_path = "player_positions.csv"
    output_video_path = "output_video_with_detections.mp4"
    
    player_tracker = PlayerTracker(model=player_model_path)
    ball_detector = BallDetector(model=ball_model_path)

    # --- End Config ---

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    tracking_data = {} 
    frame_idx = 0
    video_writer = None
    
    with VideoFrameReader(video_path) as video_reader:
        ball_detector.set_image_dimensions(video_reader.width, video_reader.height)

        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 output
        video_writer = cv2.VideoWriter(
            output_video_path, 
            fourcc, 
            video_reader.fps, 
            (video_reader.width, video_reader.height)
        )
        
        print(f"Starting process on video: {video_reader.frame_count} frames, {video_reader.width}x{video_reader.height, "FPS",video_reader.fps}")

        player_data_buffer = []
        ball_data_buffer = []
        analyst = None

        previous_speed = 0.0
        # Process frames
        for frame_img in tqdm(video_reader, total=total_frames, desc="Processing Video", unit="frame"):
            # --- Tracking ---
            player_detections, player_results = player_tracker.track_frame(frame_img)
            ball_detections, ball_results = ball_detector.detect_frame(frame_img)
            court_keypoints = court_detector.predict(frame_img)

            # initalize analyst
            if analyst is None and court_keypoints is not None:
                first_court_pts = court_keypoints
                # Format: [Top-Left, Top-Right, Bottom-Left, Bottom-Right]
                corners = [
                    (first_court_pts[0], first_court_pts[1]), # 0
                    (first_court_pts[2], first_court_pts[3]), # 1
                    (first_court_pts[4], first_court_pts[5]), # 2
                    (first_court_pts[6], first_court_pts[7])  # 3
                ]
                analyst = MatchAnalyst(video_reader.fps, corners)

            timestamp = analyst.frame_to_time(frame_idx)

            identified_players = isolate_players(player_detections, court_keypoints, top_count=1, bottom_count=1) 

            active_players = []
            if identified_players["Player 1"]: active_players.append(identified_players["Player 1"][0]['id'])
            if identified_players["Player 2"]: active_players.append(identified_players["Player 2"][0]['id'])

            p1 = identified_players["Player 1"][0] if identified_players["Player 1"] else {'px': 0, 'py': 0}
            p2 = identified_players["Player 2"][0] if identified_players["Player 2"] else {'px': 0, 'py': 0}

            player_data_buffer.append([frame_idx, p1['px'], p1['py'], p2['px'], p2['py']])


            ball_center = None
            if 99 in ball_detections:
                b = ball_detections[99]
                ball_center = ((b[0]+b[2])/2, (b[1]+b[3])/2)
            else:
                ball_x, ball_y = 0,0  # Default if ball is not found in this frame
                speed_kmh = 0

            vx, vy, speed_kmh = analyst.calculate_advanced_ball_physics(ball_center)
            
            if ball_center is not None:
                ball_x, ball_y = ball_center
            ball_data_buffer.append([frame_idx,timestamp,ball_x, ball_y,analyst.transform_to_meters((ball_x,ball_y)),speed_kmh])

            # --- Combine Data ---
            # current_frame_detections = player_detections.copy()
            # current_frame_detections.update(ball_detections)
            # tracking_data[frame_idx] = current_frame_detections

            if (speed_kmh > 0):
                previous_speed = speed_kmh

            annotated_frame = draw_detections_on_frame(frame_img, 
                                                       identified_players, 
                                                       ball_results, 
                                                       court_keypoints, 
                                                       speed=previous_speed, 
                                                       time_str=timestamp
                                                       )
            video_writer.write(annotated_frame)
            
            frame_idx += 1

    if video_writer:
        video_writer.release()
        print(f"Successfully exported video to: {os.path.abspath(output_video_path)}")

    print(f"Tracking data collected for {frame_idx} frames.")
    
    # --- Export Results ---
    # export_tracking_data_to_csv(tracking_data, output_filename)
    print("Saving tracking data to CSV...")

    with open(output_csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "p1_x", "p1_y", "p2_x", "p2_y"]) # Header
        writer.writerows(player_data_buffer) # Write all at once

    with open(ball_csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["frame","timestamp", "ball_x", "ball_y","location(m)","speed"]) # Header
        writer.writerows(ball_data_buffer) # Write all at once

print("Processing Complete.")

if __name__ == "__main__":
    print("PYTHON VERSION:"+ python_version())
    
    run_trackers()