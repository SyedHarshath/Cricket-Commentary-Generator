import subprocess
from pathlib import Path

import imageio_ffmpeg


def render_synchronized_video(video_path, commentary_wav, output_video, duration_seconds):
    video_path = Path(video_path)
    commentary_wav = Path(commentary_wav)
    output_video = Path(output_video)
    output_video.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_executable = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg_executable,
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-i", str(video_path),
        "-i", str(commentary_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "160k",
        "-t", f"{float(duration_seconds):.3f}",
        "-movflags", "+faststart",
        str(output_video),
    ]

    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=max(300, int(float(duration_seconds) * 5)),
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            "Rendering the MP4 took too long. Try a shorter input video."
        ) from error

    if result.returncode != 0 or not output_video.exists() or output_video.stat().st_size == 0:
        details = (result.stderr or "No FFmpeg details were returned.").strip()
        raise RuntimeError(
            "FFmpeg could not render the synchronized MP4. Make sure the source video "
            "is readable; details: " + details[-1500:]
        )

    return output_video