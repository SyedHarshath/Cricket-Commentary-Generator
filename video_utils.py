from pathlib import Path

import cv2

SUPPORTED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def validate_video(video_path):
    """Validate a video and return its basic properties."""
    path = Path(video_path)

    if not path.exists() or path.stat().st_size == 0:
        raise ValueError("The uploaded video is empty or missing.")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Use an MP4, MOV, AVI, or MKV video.")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(
            "OpenCV could not open this video. Try saving it as a standard H.264 MP4."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first_frame = cap.read()
    cap.release()

    if not ok or first_frame is None:
        raise ValueError("The video opened, but its frames could not be read.")

    if not fps or fps <= 0 or fps != fps:
        raise ValueError("Could not read the video's frame rate. Try converting it to MP4.")

    if not frame_count or frame_count <= 0:
        raise ValueError("Could not calculate the video length. Try a standard MP4 file.")

    duration = frame_count / fps
    if duration <= 0:
        raise ValueError("The video appears to have zero duration.")

    return {
        "fps": float(fps),
        "frame_count": int(frame_count),
        "duration": float(duration),
        "width": width,
        "height": height,
    }


def make_segments(duration, segment_seconds):
    duration = float(duration)
    segment_seconds = max(1, int(segment_seconds))

    if duration <= 0:
        return []

    segments = []
    start = 0.0

    while start < duration:
        end = min(start + segment_seconds, duration)
        segments.append((start, end))
        start = end

    if len(segments) >= 2:
        final_length = segments[-1][1] - segments[-1][0]
        if final_length < 2.5:
            segments[-2] = (segments[-2][0], segments[-1][1])
            segments.pop()

    return segments


def _pick_evenly(items, max_count):
    if len(items) <= max_count:
        return items
    if max_count <= 1:
        return [items[len(items) // 2]]

    picked = []
    for index in range(max_count):
        source_index = round(index * (len(items) - 1) / (max_count - 1))
        picked.append(items[source_index])
    return picked


def get_segment_frames(
    video_path, fps, start, end, interval, max_frames, max_side=640
):
    interval = max(0.5, float(interval))
    max_frames = max(1, int(max_frames))

    timestamps = []
    current_time = float(start)
    while current_time < float(end):
        timestamps.append(current_time)
        current_time += interval

    if not timestamps:
        timestamps = [float(start)]

    timestamps = _pick_evenly(timestamps, max_frames)
    frames = []
    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            return frames

        for timestamp in timestamps:
            frame_number = max(0, int(timestamp * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue

            height, width = frame.shape[:2]
            longest_side = max(height, width)
            if longest_side > max_side:
                scale = max_side / float(longest_side)
                new_width = max(1, int(width * scale))
                new_height = max(1, int(height * scale))
                frame = cv2.resize(frame, (new_width, new_height))

            ok, buffer = cv2.imencode(
                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
            )
            if ok:
                frames.append({"time": timestamp, "jpeg": buffer.tobytes()})
    finally:
        cap.release()

    return frames