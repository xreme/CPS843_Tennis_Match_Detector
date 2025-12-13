from platform import python_version
from TrackingPipeline import TrackingPipeline

if __name__ == "__main__":
    print("PYTHON VERSION:"+ python_version())

    # CONFIG
    video_path = "input_videos/sample1.mp4"

    # player_model_path = "yolo12n.pt"
    player_model_path = "yolo12n_openvino_model" # for intel GPU

    # ball_model_path = "models/tennis_ball_best.pt"
    ball_model_path = "models/tennis_ball_best_openvino_model" # for intel GPU

    output_filename = "combined_tracking_data_output.csv"
    ball_csv_path = "ball_tracking_data.csv"
    output_csv_path = "player_positions.csv"
    output_video_path = "output_video_with_detections_sample1.mp4"

    pipeline = TrackingPipeline(
        player_model_path=player_model_path,
        ball_model_path=ball_model_path,
        video_path=video_path,
        output_filename=output_filename,
        ball_csv_path=ball_csv_path,
        output_csv_path=output_csv_path,
        output_video_path=output_video_path
    )
    pipeline.run_trackers()