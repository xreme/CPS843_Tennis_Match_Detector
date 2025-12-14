import cv2
import numpy as np
import csv
import os
from CSVWriter import CsvWriter
from detection_utils import DetectionUtils
from tqdm import tqdm
from MatchAnalyst import MatchAnalyst
from frame_reader import VideoFrameReader
from trackers.player_detector import PlayerTracker
from trackers.ball_detector import BallDetector
from trackers.court_line_detector import CourtLineDetector

class TrackingPipeline:
    def __init__(self, video_path="input_videos/sample1.mp4",
                   player_model_path="yolo12n.pt",
                   ball_model_path="models/tennis_ball_best.pt",
                   court_model_path="models/keypoints_model_50.pth",
                   output_filename="combined_tracking_data_output.csv",
                   ball_csv_path="ball_tracking_data.csv",
                   output_csv_path="player_positions.csv",
                   output_video_path="output_video_with_detections.mp4"):
        
        self.video_path = video_path
        self.player_model_path = player_model_path
        self.ball_model_path = ball_model_path
        self.output_filename = output_filename
        self.ball_csv_path = ball_csv_path
        self.output_csv_path = output_csv_path
        self.output_video_path = output_video_path

        self.player_tracker = PlayerTracker(model=player_model_path)
        self.ball_detector = BallDetector(model=ball_model_path)
        self.court_detector = CourtLineDetector(court_model_path)
        
    
    def run_trackers(self):
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        detect_utlils = DetectionUtils()

        ball_data_writer = CsvWriter(self.ball_csv_path)
        player_data_writer = CsvWriter(self.output_csv_path)
        unified_data_writer = CsvWriter(self.output_filename)

        tracking_data = {} 
        frame_idx = 0
        video_writer = None

        ball_detection_count = 0
        player_detection_count = 0
        court_detection_count = 0

        # setup csv files with headers
        ball_data_writer.write_data(["frame","timestamp", "ball_x", "ball_y","location(m)","vx","vy","speed"], None)
        player_data_writer.write_data(  ["frame", "p1_x", "p1_y", "p2_x", "p2_y"], None)
        unified_data_writer.write_data(["frame","timestamp","players_detected","p1_x", "p1_y", "p2_x", "p2_y", "ball_x", "ball_y","ball_vx","ball_vy","ball_speed","court_detected"], None)

        with VideoFrameReader(self.video_path) as video_reader:
            self.ball_detector.set_image_dimensions(video_reader.width, video_reader.height)

            fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
            video_writer = cv2.VideoWriter(
                self.output_video_path, 
                fourcc, 
                video_reader.fps, 
                (video_reader.width, video_reader.height)
            )
            
            print(f"Starting process on video: {video_reader.frame_count} frames, {video_reader.width}x{video_reader.height, "FPS",video_reader.fps}")

            player_data_buffer = []
            ball_data_buffer = []
            unified_data_buffer = []
            analyst = None

            previous_speed = 0.0
            last_valid_court = None

            # Process frames
            for frame_img in tqdm(video_reader, total=total_frames, desc="Processing Video", unit="frame"):
                # --- Tracking ---
                player_detections, player_results = self.player_tracker.track_frame(frame_img)
                ball_detections, ball_results = self.ball_detector.detect_frame(frame_img)
                current_keypoints = self.court_detector.predict(frame_img, prev_keypoints=last_valid_court)

                if current_keypoints is not None:
                    last_valid_court = current_keypoints
                    court_keypoints = current_keypoints
                    court_detection_count += 1
                else:
                    court_keypoints = None

                # initalize analyst
                if analyst is None:
                    analyst = MatchAnalyst(video_reader.fps)
                else:
                    if analyst.found_court == False and court_keypoints is not None:
                        # set court corners for analyst
                        court_corners_std = [
                            (court_keypoints[4*2], court_keypoints[4*2+1]), # Point 4
                            (court_keypoints[6*2], court_keypoints[6*2+1]), # Point 6
                            (court_keypoints[5*2], court_keypoints[5*2+1]), # Point 5
                            (court_keypoints[7*2], court_keypoints[7*2+1])
                        ]
                        analyst.set_court_corners(court_corners_std)
                        analyst.found_court = True

                timestamp = analyst.frame_to_time(frame_idx)

                if court_keypoints is not None:
                    identified_players = detect_utlils.isolate_players(player_detections, last_valid_court, top_count=1, bottom_count=1)
                else:
                    identified_players = {"Player 1": [], "Player 2": []}

                active_players = []
                if identified_players["Player 1"]: active_players.append(identified_players["Player 1"][0]['id'])
                if identified_players["Player 2"]: active_players.append(identified_players["Player 2"][0]['id'])

                if len(active_players) == 2:
                    player_detection_count +=1

                p1 = identified_players["Player 1"][0] if identified_players["Player 1"] else {'px': 0, 'py': 0}
                p2 = identified_players["Player 2"][0] if identified_players["Player 2"] else {'px': 0, 'py': 0}

                player_data_buffer.append([frame_idx, p1['px'], p1['py'], p2['px'], p2['py']])

                ball_center = None
                if 99 in ball_detections:
                    b = ball_detections[99]
                    ball_center = ((b[0]+b[2])/2, (b[1]+b[3])/2)
                    ball_detection_count +=1
                else:
                    ball_x, ball_y = 0,0  # Default if ball is not found in this frame
                    speed_kmh = 0

                vx, vy, speed_kmh = analyst.calculate_advanced_ball_physics(ball_center)
                
                if ball_center is not None:
                    ball_x, ball_y = ball_center
                ball_data_buffer.append([frame_idx,timestamp,ball_x, ball_y,analyst.transform_to_meters((ball_x,ball_y)),vx,vy,speed_kmh])

                unified_data_buffer.append([str(frame_idx), timestamp, len(active_players), 
                                            p1['px'], p1['py'], 
                                            p2['px'], p2['py'], 
                                            ball_x, ball_y,
                                            vx, vy, speed_kmh,
                                            court_keypoints is not None])

                if (speed_kmh > 0):
                    previous_speed = speed_kmh

                annotated_frame = detect_utlils.draw_detections_on_frame(frame_img, 
                                                        identified_players, 
                                                        ball_results, 
                                                        court_keypoints, 
                                                        previous_speed, 
                                                        timestamp
                                                        )
                video_writer.write(annotated_frame)

                if(frame_idx % 100 == 0 and frame_idx > 0):
                    ball_data_writer.append_data(ball_data_buffer)
                    player_data_writer.append_data(player_data_buffer)
                    unified_data_writer.append_data(unified_data_buffer)
                    ball_data_buffer = []
                    player_data_buffer = []
                    unified_data_buffer = []
                
                frame_idx += 1

        if video_writer:
            video_writer.release()
            print(f"Successfully exported video to: {os.path.abspath(self.output_video_path)}")

        print("____________________________________")
        print(f"Tracking data collected for {frame_idx} frames.")
        print(f"Court Detected in {court_detection_count}/{frame_idx} frames.")
        print(f"Players Detected in {player_detection_count}/{frame_idx} frames.")
        print(f"Ball Detected in {ball_detection_count}/{frame_idx} frames")
        
        # --- Export Results ---
        # export_tracking_data_to_csv(tracking_data, output_filename)
        print("Saving tracking data to CSV...")
        if ball_data_buffer:
            ball_data_writer.append_data(ball_data_buffer)
        if player_data_buffer:
            player_data_writer.append_data(player_data_buffer)
        if unified_data_buffer:
            unified_data_writer.append_data(unified_data_buffer)

        print("Processing Complete.")