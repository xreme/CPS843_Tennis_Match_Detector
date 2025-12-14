import csv
from collections import deque

class RallyAnalyzer:
    def __init__(self, fps=60, hit_window_seconds=2.0):
        self.fps = fps
        self.hit_window_frames = int(hit_window_seconds * fps)
        
        self.recent_hits = deque()  # Stores frame indices of detected hits
        self.prev_vy = 0.0
        self.min_velocity_threshold = 0.05  # Ignore noise
        
    def detect_hit(self, frame_idx, current_vy, ball_speed):
        hit_detected = False
        
        if abs(current_vy) > self.min_velocity_threshold:
            if (self.prev_vy > 0 and current_vy < 0) or (self.prev_vy < 0 and current_vy > 0):
                hit_detected = True
                self.recent_hits.append(frame_idx)
        
        if (ball_speed > 50):
            hit_detected = True
            self.recent_hits.append(frame_idx)

        if(ball_speed < 30):
            hit_detected = False

        self.prev_vy = current_vy
        
        while self.recent_hits and self.recent_hits[0] < (frame_idx - self.hit_window_frames):
            self.recent_hits.popleft()

        return hit_detected

    def analyze(self, input_csv_path, output_csv_path):
        results = []
        
        with open(input_csv_path, mode='r', newline='') as infile:
            reader = csv.DictReader(infile)
            
            for row in reader:
                frame = int(row['frame'])
                timestamp = row['timestamp']
                
                court_in_view = row['court_detected'].strip().lower() == 'true'
                
                players_in_view = int(row['players_detected']) >= 2
                

                ball_speed = float(row['ball_speed'])

                current_vy = float(row['ball_vy'])
                self.detect_hit(frame, current_vy, ball_speed)

                
                is_rally = court_in_view and players_in_view and (len(self.recent_hits) > 0)
                
                results.append({
                    'frame': frame,
                    'timestamp': timestamp,
                    'is_rally': is_rally
                })

        # Save results to a new CSV using the built-in writer
        with open(output_csv_path, mode='w', newline='') as outfile:
            fieldnames = ['frame', 'timestamp', 'is_rally']
            writer = csv.DictWriter(outfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(results)
            
        print(f"Rally analysis successfully saved to {output_csv_path}")


    def extract_rally_segments(self,input_csv_path, output_csv_path):
        segments = []
        current_rally_start = None
        is_currently_in_rally = False

        with open(input_csv_path, mode='r', newline='') as infile:
            reader = csv.DictReader(infile)
            
            for row in reader:
                # Standardize boolean check from the CSV string
                is_rally_now = row['is_rally'].strip().lower() == 'true'
                timestamp = row['timestamp']

                # Case 1: Rally Starts (Flip from False to True)
                if is_rally_now and not is_currently_in_rally:
                    current_rally_start = timestamp
                    is_currently_in_rally = True

                # Case 2: Rally Ends (Flip from True to False)
                elif not is_rally_now and is_currently_in_rally:
                    segments.append({
                        'rally_start': current_rally_start,
                        'rally_end': timestamp
                    })
                    is_currently_in_rally = False
                    current_rally_start = None

            # Case 3: Handling a rally that is still active at the very last frame
            if is_currently_in_rally:
                segments.append({
                    'rally_start': current_rally_start,
                    'rally_end': timestamp
                })

        # Save the segments to a new summary CSV
        with open(output_csv_path, mode='w', newline='') as outfile:
            fieldnames = ['rally_start', 'rally_end']
            writer = csv.DictWriter(outfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerows(segments)

        print(f"Rally segments successfully saved to {output_csv_path}")
        print(f"Total rallies detected: {len(segments)}")
