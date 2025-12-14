from platform import python_version
from RallyAnalyzer import RallyAnalyzer
from TrackingPipeline import TrackingPipeline

if __name__ == "__main__":
    print("PYTHON VERSION:"+ python_version())

    # CONFIG ------------------------------------------------
    file_name = "sample1.mp4"
    video_path = f"input_videos/{file_name}"

    player_model_path = "yolo12n.pt"
    # player_model_path = "yolo12n_openvino_model" # for Intel hardware

    ball_model_path = "models/tennis_ball_best.pt"
    # ball_model_path = "models/tennis_ball_best_openvino_model" # for Intel hardware

    output_filename = f"output/{file_name.strip(".")}_combined_tracking_data_output.csv"
    ball_csv_path = f"output/{file_name.strip(".")}_ball_tracking_data.csv"
    output_csv_path = f"output/{file_name.strip(".")}_player_positions.csv"
    output_video_path = f"output/{file_name}"

    pipeline = TrackingPipeline(
        player_model_path=player_model_path,
        ball_model_path=ball_model_path,
        video_path=video_path,
        output_filename=output_filename,
        ball_csv_path=ball_csv_path,
        output_csv_path=output_csv_path,
        output_video_path=output_video_path
    )
    #-----------------------------------------------------------
    
    pipeline.run_trackers()

    analyzer = RallyAnalyzer(fps=60)
    analyzer.analyze(output_filename, f"output/{file_name.strip('.')}rally_results.csv")
    analyzer.extract_rally_segments(f"output/{file_name.strip('.')}rally_results.csv", f"output/{file_name.strip('.')}rally_results_segments.csv")