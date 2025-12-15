import os
import subprocess
import cv2
import sys
import numpy as np
from CsvWriter import CsvWriter


def frame_to_time(frame_number, fps):
    total_seconds = frame_number / fps
    minutes = int(total_seconds // 60)
    seconds = (total_seconds % 60)
    return f"{minutes:02d}:{seconds:04.1f}"


def extract_frames(video_path, fps=1):
    """Given a video and frames per second, a png of the frame is
    extracted from the video

    Keyword arguments:
    video_path -- a file path to the video
    fps -- the number of frames to be extracted per each second of video

    Return: None
    """

    os.makedirs(f"frames/", exist_ok=True)

    # FFmpeg command (no re-encoding for speed)
    ffmpeg_cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={fps}",
        f'./frames/frame_%04d.png'
    ]

    # Run FFmpeg
    try:
        subprocess.run(ffmpeg_cmd, check=True)
        print(f"Successfully extracted frames to {video_path}!")
    except subprocess.CalledProcessError as e:
        print(f"Error extracting frames: {e}")


def get_white_mask_hough_lines(image, sensitivity=80):
    """Given an image and white sensitivity, hough
    lines are extracted from an image

    Keyword arguments:
    image -- an image read from cv2
    sensitivity -- a number for how sensitive the
    masking should be done on close to white colours

    Return: list of values representing Hough lines from the image
    """

    hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # define a threshold for white in the image
    lower_white = np.array([0, 0, 255 - sensitivity])
    upper_white = np.array([255, sensitivity, 255])

    # find white in the image, used to find white tennis lines
    mask = cv2.inRange(hsv_image, lower_white, upper_white)
    result = cv2.bitwise_and(image, image, mask=mask)

    # blur the masked image and perform edge detection
    blurred = cv2.GaussianBlur(result, (7, 7), 0)
    edges = cv2.Canny(blurred, 100, 200)

    return cv2.HoughLines(edges, 1, np.pi/180, threshold=150)


def calculate_length(line):
    """Given a line defined by cv2, specifically a Hough line,
    return its length

    Keyword arguments:
    line -- a cv2 line

    Return: length of the line
    """

    rho, _ = line
    return abs(rho)


def average_similar_lines(lines, rho_threshold=10, theta_threshold=np.pi/180*10):
    """Given a many lines in an image, average lines that are very similar and close
    to eachother

    Keyword arguments:
    lines -- list of cv2 lines
    rho_threshold -- threshold for similar rho values of each line
    theta_threshold -- threshold for similar theta values of each line

    Return: list of lines which are the result of averaging the inputted lines
    """

    if len(lines) == 0:
        return lines
    grouped_lines = []

    # group similar lines
    for line in lines:
        rho, theta = line[0]
        matched_group = None
        for group in grouped_lines:
            u_rho, u_theta = group[0]
            # if two lines have close enough rho and theta values they're put in the same group
            if (abs(u_rho - rho) < rho_threshold and abs(u_theta - theta) < theta_threshold) or \
                    (abs(u_rho + rho) < rho_threshold and abs(u_theta - (theta + np.pi)) % (2 * np.pi) < theta_threshold):
                matched_group = group
                break
            if matched_group:
                break
        if matched_group:
            matched_group.append((rho, theta))
        else:
            grouped_lines.append([(rho, theta)])

    # compute weighted average for each group
    unified_lines = []
    for group in grouped_lines:
        # longer lines are weighted more heavily since they're more reliable
        total_weight = sum(calculate_length(line) for line in group)
        average_rho = sum(rho * calculate_length((rho, theta))
                          for rho, theta in group) / total_weight
        average_theta = sum(theta * calculate_length((rho, theta))
                            for rho, theta in group) / total_weight
        unified_lines.append((average_rho, average_theta))

    return np.array([[line] for line in unified_lines], dtype=np.float32)


def segment_line_directions(lines, horizontal_threshold):
    """Seperate lines into horizontal and non-horizontal lines

    Keyword arguments:
    lines -- list of cv2 lines
    horizontal_threshold -- threshold for what is considered as a horizontal line

    Return: a tuple of two lists, one for horizontal lines the other for
    non-horizontal lines
    """

    if len(lines) == 0:
        return (lines, lines)

    vertical_lines = []
    horizontal_lines = []

    for line in lines:
        rho, theta = line[0]
        # if a line's angle is close to 90 then it's horizontal
        if abs(theta - np.pi/2) < horizontal_threshold:
            horizontal_lines.append((rho, theta))
        else:
            vertical_lines.append((rho, theta))

    vertical_np = np.array([[line]
                            for line in vertical_lines], dtype=np.float32)
    horizontal_np = np.array([[line]
                              for line in horizontal_lines], dtype=np.float32)

    return (vertical_np, horizontal_np)


def intersection(line1, line2):
    """Finds the intersection of two lines given in Hesse normal form

    Keyword arguments:
    line1 -- a cv2 line
    line2 -- a cv2 line

    Return: closest integer pixel locations
    """
    rho1, theta1 = line1[0]
    rho2, theta2 = line2[0]
    A = np.array([
        [np.cos(theta1), np.sin(theta1)],
        [np.cos(theta2), np.sin(theta2)]
    ])
    b = np.array([[rho1], [rho2]])
    x0, y0 = np.linalg.solve(A, b)
    x0, y0 = int(np.round(x0)), int(np.round(y0))
    return [[x0, y0]]


def segmented_intersections(vertical, horizontal):
    """Find the intersection between vertical and horizontal lines

    Keyword arguments:
    vertical -- list of vertical lines
    horizontal -- list of horizontal lines

    Return: list of intersection points
    """

    intersections = []
    for vert in vertical:
        for horz in horizontal:
            intersections.append(intersection(vert, horz))

    return intersections


def get_court_points(image, average_rho_thresh=10):
    """Find the key points of a tennis court image

    Keyword arguments:
    image -- a cv2 image, specifically one from a tennis match
    average_rho_thresh -- a threshold for how hough lines found in the image are averaged together

    Return: list of points which define the key parts of a tennis court
    """

    small = cv2.resize(image, None, fx=0.5, fy=0.5)
    lines = get_white_mask_hough_lines(small)
    if not lines is None:
        lines = average_similar_lines(lines, average_rho_thresh)
        v_lines, h_lines = segment_line_directions(lines, 0.1)
        return segmented_intersections(v_lines, h_lines)
    else:
        return np.array([])


def get_timestamp_ranges(number_of_frames, fps, is_court_frame):
    """Get time stamp ranges based on of a frame is considered True or False

    Keyword arguments:
    number_of_frames -- the number of frames being processed
    fps -- the fps of at which the frames were taken from a video
    is_court_frame -- a boolean list indicating if a frame is a court frame or not

    Return: A list of timestamp ranges where is_court_frame is consecutively True
    """

    court_visible_time_ranges = []
    i = 0

    while i < number_of_frames:
        # the start of the video is 0
        if i == 0:
            court_start = 0
        # otherwise offset by 1 for 0 indexing
        else:
            court_start = (i + 1) / fps

        current_court_frame = is_court_frame[i]

        # slide the window across the list if there are more values and the next value is the same
        while i + 1 < number_of_frames and is_court_frame[i + 1] == current_court_frame:
            i += 1

        court_end = (i + 1) / fps

        # only if there were consecutive Trues add to the time ranges
        if current_court_frame:
            court_visible_time_ranges.append((court_start, court_end))
        i += 1

    return court_visible_time_ranges


def main():
    fps = 1
    video_name = "USOpen2025FinalShortHighlights"
    extract_frames(f"./input_videos/{video_name}.mp4", fps)

    path = './frames'
    all_frames = os.listdir(path)

    is_court_frame = []
    frame_points = []

    for file in all_frames:
        image = cv2.imread(f'{path}/{file}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        court_points = get_court_points(image)

        if len(court_points) == 0:
            is_court_frame.append(False)
            frame_points.append(None)
        else:
            is_court_frame.append(True)
            frame_points.append(frame_points)

    # print(get_timestamp_ranges(number_of_frames, fps, is_court_frame))

    individual_timestamps = [[frame_no, frame_to_time(frame_no, fps), is_court]
                             for frame_no, is_court in enumerate(is_court_frame)]

    # write per frame results to csv
    data_writer = CsvWriter("./hough_lines_results_data.csv")
    data_writer.write_data(
        ["frame", "timestamp", "is_rally"], None)

    data_writer.append_data(individual_timestamps)


if __name__ == "__main__":
    main()
    # print(os.getcwd())
