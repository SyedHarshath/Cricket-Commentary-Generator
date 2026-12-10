# Cricket Commentary Generator — Synchronized Video, Audio, and Transcript

A beginner-friendly, local-only project for Windows 11. Upload a short cricket video, generate timestamped commentary with a pretrained vision-language model, create offline speech, and render a **new MP4 that plays the video and commentary together**. A timestamped transcript is shown beside the generated video.

- No paid services or API keys.
- The model runs locally through Ollama.
- Speech is generated offline using Windows voices through `pyttsx3`.
- The commentary WAV is built on a timeline whose duration matches the input video (to the nearest millisecond). Silence between commentary segments is intentional.
- This is segment-level synchronization, not broadcast-grade ball-by-ball analysis. The model sees sampled still frames and can miss fast actions.

## 1. Updated workflow

```mermaid
flowchart TD
    A[Upload cricket video] --> B[Read video duration and sample frames]
    B --> C[Local Qwen2.5-VL model analyzes each segment]
    C --> D[Generate short timestamped commentary]
    D --> E[Offline TTS creates speech for each segment]
    E --> F[Place speech at its segment timestamp]
    F --> G[Create a WAV timeline matching video duration]
    G --> H[FFmpeg combines video and commentary audio into an MP4]
    H --> I[Play synchronized MP4 and show timestamped transcript]
    I --> J[Download MP4, WAV, TXT, SRT, and JSON]
```

**Important:** Play the **Generated synchronized video** in the results section. The original upload preview does not contain generated commentary. The final MP4 has the commentary audio embedded in it, so video and sound use the same playback clock. The transcript is displayed beside the player with timestamps; this version does not highlight each sentence live as the video plays.

## 2. Project structure

Create a folder named `cricket-commentary-generator` with these files:

```text
cricket-commentary-generator/
├── app.py                  # Streamlit interface and complete workflow
├── video_utils.py          # Video validation, frame sampling, segment planning
├── commentary_utils.py     # Local vision model and transcript utilities
├── audio_utils.py          # Offline speech and exact-duration audio timeline
├── render_utils.py         # Render the final MP4 using local FFmpeg
├── test_ollama.py          # Check the local model before running the app
├── requirements.txt        # Python packages
├── .gitignore
├── README.md
├── .venv/                  # Created during installation
└── outputs/                # Created automatically
```

## 3. Install the requirements (Windows 11 / PowerShell)

### Step 1 — Check Python

Open PowerShell and run:

```powershell
python --version
```

Use Python 3.10 if possible. If `python` is not the right version, check:

```powershell
py -3.10 --version
```

### Step 2 — Create the folder and virtual environment

```powershell
cd $HOME
mkdir cricket-commentary-generator
cd cricket-commentary-generator
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Every command below should be run from the project folder with `(.venv)` active.

### Step 3 — Install Ollama and download the model

1. Install Ollama from <https://ollama.com/download>.
2. Close and reopen PowerShell, return to the project folder, and activate the environment again.
3. Check Ollama:

```powershell
ollama --version
ollama list
```

4. Download the vision-language model (one-time download, several GB):

```powershell
ollama pull qwen2.5vl:3b
ollama list
```

Keep the Ollama app running while using the project. This uses a local model; no API key is needed.

### Step 4 — Create `requirements.txt` and install packages

Paste the code from **File 1** below into `requirements.txt`, then run:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5 — Create the remaining files

In VS Code, open the project folder and create each filename listed in section 2. Paste the corresponding code from section 4 into each file. Be careful to use the exact filename; for example, `app.py`, not `app.py.txt`.

### Step 6 — Test the local model

After creating `test_ollama.py`, run:

```powershell
python test_ollama.py
```

It should confirm that Ollama is reachable and that `qwen2.5vl:3b` can describe a test image. Fix this test before running the whole app.

### Step 7 — Run the application

```powershell
streamlit run app.py
```

Open <http://localhost:8501> if the browser does not open automatically.

## 4. Complete code files

### File 1 — `requirements.txt`

```text
streamlit>=1.35
opencv-python>=4.8
numpy>=1.24
ollama>=0.5.1
pyttsx3>=2.90
pydub>=0.25.1
imageio-ffmpeg>=0.4.9
```

### File 2 — `video_utils.py`

```python
"""Video reading and frame-sampling helpers."""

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
    """Split the complete video timeline into continuous segments."""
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

    # Avoid a tiny final segment by joining it to the previous segment.
    if len(segments) >= 2:
        final_length = segments[-1][1] - segments[-1][0]
        if final_length < 2.5:
            segments[-2] = (segments[-2][0], segments[-1][1])
            segments.pop()

    return segments


def _pick_evenly(items, max_count):
    """Choose up to max_count timestamps spread across a list."""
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
    """Extract a few resized JPEG frames from one time segment."""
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
```

### File 3 — `commentary_utils.py`

```python
"""Call the local vision-language model and format the transcript."""

import json

import ollama

MODEL_NAME = "qwen2.5vl:3b"
OLLAMA_HOST = "http://localhost:11434"


def format_time(seconds):
    """Format seconds as HH:MM:SS."""
    total_seconds = max(0, int(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds_part = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"


def make_client():
    return ollama.Client(host=OLLAMA_HOST)


def check_ollama_ready(client):
    """Raise a helpful error if Ollama or the model is unavailable."""
    try:
        client.list()
    except Exception as error:
        raise RuntimeError(
            "Cannot connect to Ollama. Start the Ollama app and try again. "
            f"Details: {error}"
        )

    try:
        client.show(MODEL_NAME)
    except Exception as error:
        raise RuntimeError(
            f"The model {MODEL_NAME} is not installed. Run 'ollama pull {MODEL_NAME}'. "
            f"Details: {error}"
        )


def build_prompt(start, end, number_of_frames, user_context):
    """Ask for short, cautious commentary based only on visible evidence."""
    prompt = (
        "You are writing a short demo cricket commentary from still frames sampled "
        f"in time order between {format_time(start)} and {format_time(end)}. "
        f"You are shown {number_of_frames} frames.\n\n"
        "Rules:\n"
        "- Describe only things reasonably visible in the frames.\n"
        "- Never invent player names, team names, score, runs, speed, boundaries, "
        "wickets, or the result of the delivery.\n"
        "- Do not claim to track the ball from still frames.\n"
        "- If uncertain, use cautious words such as 'appears to'.\n"
        "- Keep the commentary to ONE short sentence and no more than 14 words.\n"
        "- Make it suitable for a calm sports commentator.\n"
    )

    if user_context.strip():
        prompt += "User-supplied context (not independently verified): " + user_context + "\n"

    prompt += (
        "Reply in this exact format and nothing else:\n"
        "OBSERVATION: one short factual sentence about what is visible\n"
        "COMMENTARY: one short commentary sentence, maximum 14 words"
    )
    return prompt


def parse_model_reply(reply):
    """Separate OBSERVATION and COMMENTARY if the model follows the format."""
    text = reply.strip()
    upper_text = text.upper()
    observation_position = upper_text.find("OBSERVATION:")
    commentary_position = upper_text.find("COMMENTARY:")

    if commentary_position >= 0:
        commentary = text[commentary_position + len("COMMENTARY:"):].strip()
        if observation_position >= 0 and observation_position < commentary_position:
            observation = text[
                observation_position + len("OBSERVATION:"):commentary_position
            ].strip()
        else:
            observation = ""
        return observation, commentary

    return "", text


def describe_segment(client, frames, start, end, user_context, force_cpu=False):
    """Ask Ollama to describe one segment's sampled frames."""
    if not frames:
        return "No readable frames were available.", "Play continues on the cricket field."

    prompt = build_prompt(start, end, len(frames), user_context)
    images = [frame["jpeg"] for frame in frames]
    options = {"temperature": 0.3, "num_predict": 120}
    if force_cpu:
        options["num_gpu"] = 0

    try:
        response = client.chat(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt, "images": images}],
            options=options,
        )
    except Exception as error:
        message = str(error)
        if "memory" in message.lower():
            raise RuntimeError(
                "The local model may have run out of memory. Reduce frames per segment "
                "or select 'Force CPU'. Details: " + message
            )
        raise RuntimeError("The local model call failed: " + message)

    observation, commentary = parse_model_reply(response["message"]["content"])
    if not commentary:
        commentary = "Play continues as the players prepare for the next delivery."
    return observation, commentary


def build_transcript(segments, video_name, video_duration):
    """Build a readable transcript using the text actually spoken by the TTS."""
    lines = [
        "AI-GENERATED CRICKET COMMENTARY",
        f"Source video: {video_name}",
        f"Video duration: {video_duration:.3f} seconds",
        "The commentary starts at each segment timestamp. Silence between speech clips is intentional.",
        "The transcript uses the text selected for the generated speech.",
        "",
    ]

    for segment in segments:
        start = segment["start"]
        end = segment["end"]
        spoken_text = segment.get("spoken_text") or segment.get("commentary", "")
        lines.append(f"[{format_time(start)} - {format_time(end)}] {spoken_text}")

    return "\n".join(lines)


def segments_to_json(segments, video_name, video_duration):
    data = {
        "title": "AI-generated synchronized cricket commentary",
        "video": video_name,
        "model": MODEL_NAME,
        "video_duration_seconds": round(float(video_duration), 3),
        "audio_timeline_duration_seconds": round(float(video_duration), 3),
        "synchronization": "Narration is placed at each segment start; silent gaps are intentional.",
        "segments": segments,
    }
    return json.dumps(data, indent=2, ensure_ascii=False)


def _srt_timestamp(seconds):
    """Convert seconds to the SRT timestamp format HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    seconds_part = (total_ms % 60_000) // 1000
    milliseconds = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d},{milliseconds:03d}"


def build_srt(segments):
    """Create subtitle entries timed to the actual spoken clips."""
    entries = []
    subtitle_number = 1

    for segment in segments:
        spoken_text = segment.get("spoken_text", "").strip()
        speech_start = segment.get("speech_start")
        speech_end = segment.get("speech_end")

        if not spoken_text or speech_start is None or speech_end is None:
            continue
        if speech_end <= speech_start:
            continue

        entries.append(str(subtitle_number))
        entries.append(
            _srt_timestamp(speech_start) + " --> " + _srt_timestamp(speech_end)
        )
        entries.append(spoken_text)
        entries.append("")
        subtitle_number += 1

    return "\n".join(entries)
```

### File 4 — `audio_utils.py`

This file generates speech **separately for each commentary segment**. It tries a few speech rates and shortens a line if necessary, so speech from one segment does not spill into the next one. Each clip is placed at that segment's start time in a silent WAV timeline. The final WAV duration equals the video duration to the nearest millisecond.

```python
"""Offline TTS and synchronized commentary audio timeline."""

import subprocess
import sys
import tempfile
from pathlib import Path

from pydub import AudioSegment

SAMPLE_RATE = 22050

# Run Windows SAPI speech in a separate Python process for better reliability.
_TTS_SCRIPT = r'''
import sys
import pyttsx3

text_path = sys.argv[1]
output_path = sys.argv[2]
rate = int(sys.argv[3])

with open(text_path, "r", encoding="utf-8") as file:
    text = file.read()

engine = pyttsx3.init()
engine.setProperty("rate", rate)

# Prefer a common English voice when one is installed.
for voice in engine.getProperty("voices"):
    name = (voice.name or "").lower()
    if "english" in name or "david" in name or "zira" in name or "mark" in name:
        engine.setProperty("voice", voice.id)
        break

engine.save_to_file(text, output_path)
engine.runAndWait()
engine.stop()
'''


def text_to_wav(text, wav_path, rate=180, timeout_seconds=120):
    """Convert one short text passage into a WAV file offline."""
    if not text or not text.strip():
        raise RuntimeError("There is no text to speak.")

    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    if wav_path.exists():
        wav_path.unlink()

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".txt", delete=False, encoding="utf-8"
    ) as temporary_file:
        temporary_file.write(text)
        text_path = Path(temporary_file.name)

    try:
        result = subprocess.run(
            [sys.executable, "-c", _TTS_SCRIPT, str(text_path), str(wav_path), str(rate)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Offline speech generation took too long.") from error
    finally:
        text_path.unlink(missing_ok=True)

    if result.returncode != 0:
        raise RuntimeError(
            "pyttsx3 failed. Check that a Windows speech voice is installed. "
            + result.stderr.strip()
        )

    if not wav_path.exists() or wav_path.stat().st_size == 0:
        raise RuntimeError(
            "No WAV was generated. Check Windows Settings > Time & language > Speech."
        )

    return wav_path


def _limit_words(text, maximum_words):
    """Keep a short beginning of the commentary for a segment's time slot."""
    words = text.strip().split()
    if len(words) <= maximum_words:
        return text.strip()

    shortened = " ".join(words[:maximum_words]).rstrip(",;:")
    if shortened and shortened[-1] not in ".!?":
        shortened += "."
    return shortened


def _make_fitting_clip(text, slot_ms, temporary_folder, segment_number):
    """Return a speech clip that fits in a segment, or None for a tiny slot."""
    # Try the complete line first, then shorter versions if speech is too long.
    word_limits = [14, 10, 7]
    speech_rates = [180, 210, 240, 260]
    available_ms = max(0, int(slot_ms) - 100)

    if available_ms < 500:
        return None, ""

    for word_limit in word_limits:
        speech_text = _limit_words(text, word_limit)
        if not speech_text:
            continue

        for rate in speech_rates:
            wav_path = Path(temporary_folder) / (
                f"segment_{segment_number}_{word_limit}_{rate}.wav"
            )
            text_to_wav(speech_text, wav_path, rate=rate)
            audio = AudioSegment.from_wav(wav_path)
            audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)

            if len(audio) <= available_ms:
                return audio, speech_text

    # A very brief fallback is preferable to speech overlapping the next segment.
    fallback_text = "Play continues at the crease."
    fallback_path = Path(temporary_folder) / f"segment_{segment_number}_fallback.wav"
    text_to_wav(fallback_text, fallback_path, rate=260)
    fallback_audio = AudioSegment.from_wav(fallback_path)
    fallback_audio = (
        fallback_audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
    )

    if len(fallback_audio) <= available_ms:
        return fallback_audio, fallback_text

    return None, ""


def create_timeline_audio(segments, video_duration, output_wav):
    """Place each speech clip at its timestamp on a full-length WAV timeline."""
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)

    total_ms = max(1, int(round(float(video_duration) * 1000)))
    timeline = AudioSegment.silent(
        duration=total_ms, frame_rate=SAMPLE_RATE
    ).set_channels(1).set_sample_width(2)

    with tempfile.TemporaryDirectory(prefix="cricket_tts_") as temporary_folder:
        for number, segment in enumerate(segments, start=1):
            start_ms = max(0, int(round(float(segment["start"]) * 1000)))
            slot_ms = max(
                0,
                int(round((float(segment["end"]) - float(segment["start"])) * 1000)),
            )

            audio, spoken_text = _make_fitting_clip(
                segment.get("commentary", ""), slot_ms, temporary_folder, number
            )

            if audio is None:
                # This can happen for an extremely short video segment.
                segment["spoken_text"] = ""
                segment["speech_start"] = None
                segment["speech_end"] = None
                continue

            # The clip fits within its segment, so it cannot overlap the next one.
            timeline = timeline.overlay(audio, position=start_ms)
            segment["spoken_text"] = spoken_text
            segment["speech_start"] = round(start_ms / 1000.0, 3)
            segment["speech_end"] = round((start_ms + len(audio)) / 1000.0, 3)

    # Guarantee exact target length at millisecond resolution.
    if len(timeline) < total_ms:
        timeline += AudioSegment.silent(duration=total_ms - len(timeline), frame_rate=SAMPLE_RATE)
    timeline = timeline[:total_ms]
    timeline.export(output_wav, format="wav")

    return output_wav
```

### File 5 — `render_utils.py`

This file uses the FFmpeg executable installed by `imageio-ffmpeg`. It replaces the original video's audio with the synchronized commentary track and creates an MP4 that can be played as one file.

```python
"""Render a video file with the generated commentary soundtrack."""

import subprocess
from pathlib import Path

import imageio_ffmpeg


def render_synchronized_video(video_path, commentary_wav, output_video, duration_seconds):
    """Mux the original video stream and commentary WAV into a new MP4."""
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
```

### File 6 — `app.py`

```python
"""Streamlit app for synchronized cricket commentary."""

import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

from audio_utils import create_timeline_audio
from commentary_utils import (
    MODEL_NAME,
    build_srt,
    build_transcript,
    check_ollama_ready,
    describe_segment,
    make_client,
    segments_to_json,
)
from render_utils import render_synchronized_video
from video_utils import get_segment_frames, make_segments, validate_video

OUTPUT_ROOT = Path("outputs")

st.set_page_config(page_title="Cricket Commentary Generator", page_icon="🏏", layout="wide")
st.title("🏏 Cricket Commentary Generator")
st.caption(
    "Local AI commentary with synchronized video playback, offline speech, "
    "and a timestamped transcript. No API keys are required."
)

st.sidebar.header("Settings")
segment_seconds = st.sidebar.slider("Segment length (seconds)", 6, 10, 8)
frame_interval = st.sidebar.slider("Sample frames every (seconds)", 1, 4, 2)
max_frames = st.sidebar.slider("Maximum frames per segment", 1, 4, 3)
force_cpu = st.sidebar.checkbox("Force CPU (slower, may reduce GPU memory use)", value=False)
user_context = st.sidebar.text_area(
    "Optional context (only if you know it is true)",
    placeholder="For example: local practice match; right-handed batter",
)

uploaded = st.file_uploader(
    "Upload a short cricket video", type=["mp4", "mov", "avi", "mkv"]
)

if uploaded is not None:
    st.caption("Original upload preview — generated commentary is added after processing.")
    st.video(uploaded)


def run_pipeline(uploaded_file):
    """Run analysis, create a synchronized audio timeline, and render the MP4."""
    if uploaded_file.size == 0:
        raise ValueError("The uploaded video is empty.")

    status = st.empty()
    progress = st.progress(0.0)

    status.info("Checking the local model...")
    client = make_client()
    check_ollama_ready(client)

    run_folder = OUTPUT_ROOT / ("run_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    run_folder.mkdir(parents=True, exist_ok=True)

    source_suffix = Path(uploaded_file.name).suffix.lower() or ".mp4"

    # Keep the input file available until the final MP4 has been rendered.
    with tempfile.TemporaryDirectory(prefix="cricket_video_") as temporary_folder:
        input_video = Path(temporary_folder) / ("input" + source_suffix)
        input_video.write_bytes(uploaded_file.getbuffer())

        status.info("Reading video properties...")
        info = validate_video(input_video)
        duration = info["duration"]
        segment_plan = make_segments(duration, segment_seconds)

        if not segment_plan:
            raise ValueError("No video segments could be created from this file.")

        results = []
        for number, (start, end) in enumerate(segment_plan, start=1):
            status.info(
                f"Analyzing segment {number}/{len(segment_plan)} "
                f"({start:.1f}s to {end:.1f}s)..."
            )
            frames = get_segment_frames(
                input_video,
                info["fps"],
                start,
                end,
                frame_interval,
                max_frames,
            )

            if frames:
                observation, commentary = describe_segment(
                    client, frames, start, end, user_context.strip(), force_cpu
                )
            else:
                observation = "No readable frames were available."
                commentary = "Play continues on the cricket field."

            results.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "frames_used": len(frames),
                    "frame_times": [round(frame["time"], 3) for frame in frames],
                    "observation": observation,
                    "commentary": commentary,
                }
            )
            progress.progress(number / len(segment_plan) * 0.65)

        status.info("Generating offline speech and placing it on the video timeline...")
        commentary_wav = run_folder / "commentary.wav"
        create_timeline_audio(results, duration, commentary_wav)
        progress.progress(0.78)

        transcript = build_transcript(results, uploaded_file.name, duration)
        json_text = segments_to_json(results, uploaded_file.name, duration)
        srt_text = build_srt(results)

        (run_folder / "commentary.txt").write_text(transcript, encoding="utf-8")
        (run_folder / "commentary.json").write_text(json_text, encoding="utf-8")
        (run_folder / "commentary.srt").write_text(srt_text, encoding="utf-8")

        status.info("Rendering the video with synchronized commentary audio...")
        output_video = run_folder / "cricket_commentary.mp4"
        render_synchronized_video(input_video, commentary_wav, output_video, duration)
        progress.progress(1.0)

    status.success("Done! The generated MP4 includes the commentary soundtrack.")

    return {
        "video_bytes": output_video.read_bytes(),
        "wav_bytes": commentary_wav.read_bytes(),
        "transcript": transcript,
        "json_text": json_text,
        "srt_text": srt_text,
        "folder": str(run_folder.resolve()),
        "duration": duration,
        "model": MODEL_NAME,
    }


if st.button("Generate synchronized commentary", type="primary", disabled=uploaded is None):
    try:
        with st.spinner("Processing the video. The first model call can take a while..."):
            st.session_state["result"] = run_pipeline(uploaded)
    except (ValueError, RuntimeError) as error:
        st.session_state.pop("result", None)
        st.error(str(error))
    except Exception as error:
        st.session_state.pop("result", None)
        st.error("Something unexpected went wrong: " + str(error))

result = st.session_state.get("result")
if result:
    st.divider()
    st.header("Generated synchronized video")
    st.caption(
        f"Duration: {result['duration']:.3f} seconds | Model: {result['model']} | "
        "The commentary is embedded in this MP4. Play this video to hear it in sync."
    )

    video_column, transcript_column = st.columns([1.35, 1])
    with video_column:
        st.video(result["video_bytes"], format="video/mp4")
        st.download_button(
            "Download synchronized MP4",
            result["video_bytes"],
            file_name="cricket_commentary.mp4",
            mime="video/mp4",
        )
        st.download_button(
            "Download full-length commentary WAV",
            result["wav_bytes"],
            file_name="commentary.wav",
            mime="audio/wav",
        )

    with transcript_column:
        st.subheader("Timestamped text transcript")
        st.text_area(
            "Transcript",
            result["transcript"],
            height=440,
            label_visibility="collapsed",
        )
        st.download_button(
            "Download transcript (.txt)",
            result["transcript"].encode("utf-8"),
            file_name="commentary.txt",
            mime="text/plain",
        )
        st.download_button(
            "Download subtitles (.srt)",
            result["srt_text"].encode("utf-8"),
            file_name="commentary.srt",
            mime="application/x-subrip",
        )
        st.download_button(
            "Download details (.json)",
            result["json_text"].encode("utf-8"),
            file_name="commentary.json",
            mime="application/json",
        )

    st.info(
        "The WAV timeline is padded with silence to match the video duration. "
        "Commentary begins at each segment timestamp and may stop before the segment ends. "
        "The timestamped transcript is visible beside the player, but it is not live-highlighted."
    )
    st.caption("Files saved locally in: " + result["folder"])
```

### File 7 — `test_ollama.py`

```python
"""Check Ollama and confirm the local vision model can describe an image."""

import cv2
import numpy as np

from commentary_utils import MODEL_NAME, check_ollama_ready, make_client

client = make_client()

try:
    check_ollama_ready(client)
except RuntimeError as error:
    print("PROBLEM:", error)
    raise SystemExit(1)

print("Ollama is reachable.")
print("Model is available:", MODEL_NAME)

# Create a simple red image to test the model's vision input.
image = np.zeros((200, 200, 3), dtype=np.uint8)
image[:, :] = (0, 0, 255)
ok, buffer = cv2.imencode(".jpg", image)
if not ok:
    raise SystemExit("Could not encode the test image.")

print("Asking the model to describe the test image. The first call can be slow...")
response = client.chat(
    model=MODEL_NAME,
    messages=[
        {
            "role": "user",
            "content": "Describe this image in one short sentence.",
            "images": [buffer.tobytes()],
        }
    ],
)
print("Model says:", response["message"]["content"])
print("Test completed successfully.")
```

### File 8 — `.gitignore`

```text
.venv/
__pycache__/
*.pyc
outputs/
*.tmp
.streamlit/secrets.toml
```

### File 9 — `README.md`

```markdown
# Cricket Commentary Generator — Synchronized Video Demo

This local app analyzes a cricket video with a pretrained vision-language model, generates offline speech for short segments, builds a full-length audio timeline, and renders an MP4 with the narration embedded. A timestamped transcript and SRT subtitle file are also produced.

## Requirements
- Windows 11
- Python 3.10 recommended
- Ollama installed and running
- The local `qwen2.5vl:3b` model downloaded

## Setup

```powershell
cd $HOME\cricket-commentary-generator
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5vl:3b
python test_ollama.py
```

## Run

```powershell
streamlit run app.py
```

Open http://localhost:8501, upload a short cricket video, and click **Generate synchronized commentary**. Play the **Generated synchronized video** in the results section to hear the commentary with the footage.

## Outputs
- `cricket_commentary.mp4`: video with the commentary track embedded
- `commentary.wav`: commentary placed on an audio timeline matching the video duration
- `commentary.txt`: timestamped text transcript
- `commentary.srt`: subtitle entries timed to the spoken clips
- `commentary.json`: segment observations, timestamps, and metadata

## Limitations
The model uses a few sampled frames per segment. It may miss fast events and does not reliably detect the ball, exact scores, wickets, boundaries, or player identities. Commentary is synchronized at segment level, not frame-perfectly. Silence between spoken lines is intentional. The video audio is replaced by the generated commentary track in this version.
```

## 5. Run and test the updated project

1. Confirm Ollama is running and `python test_ollama.py` succeeds.
2. Start the app with `streamlit run app.py`.
3. Upload a **10–30 second** cricket clip for the first test. Long videos take longer because each segment needs model inference and speech generation.
4. Click **Generate synchronized commentary** and wait for the processing to finish.
5. In the results area, play **Generated synchronized video**. The commentary is embedded in this MP4 and should play automatically with the video.
6. Read the timestamped transcript beside the video. Download the MP4, full-length WAV, transcript, SRT subtitles, and JSON details as needed.
7. The generated files are also saved in a new folder under `outputs/` for each run.

## 6. How synchronization works

- The app reads the video's duration and makes segments that cover the complete timeline.
- The vision-language model generates one short commentary line per segment.
- The app creates a separate offline speech clip for each line. If a line is too long for its segment, the code tries a faster voice rate and then a shorter version.
- The speech clips are placed at their segment start timestamps in an otherwise silent WAV track.
- The WAV track is padded or trimmed to the video duration at millisecond resolution.
- FFmpeg embeds this audio track into a new MP4. When you play that MP4, the browser plays video and commentary on one shared playback timeline.

**Precision note:** this is segment-level synchronization. It does not infer the exact frame of bat-ball contact or dynamically highlight transcript text during playback. MP4 frame timing and audio encoding can also introduce tiny container-level rounding differences.

## 7. Troubleshooting

### `ollama` is not recognized
Close and reopen PowerShell after installing Ollama. Confirm the Ollama app is running, then run `ollama --version`.

### The model is missing
Run `ollama pull qwen2.5vl:3b`, then `ollama list`.

### The local model runs out of memory or is slow
Reduce **Maximum frames per segment** to 1 or 2, shorten the video, close GPU-heavy applications, or select **Force CPU**. CPU inference may be much slower.

### `pyttsx3` does not generate a WAV
Check that a Windows speech voice is installed under **Settings → Time & language → Speech**, then run:

```powershell
pip install --upgrade pyttsx3 pywin32 comtypes
```

### The MP4 rendering fails
Try converting the source to a standard H.264 MP4. Ensure the input file is not corrupt and that the `imageio-ffmpeg` package installed successfully:

```powershell
pip install --upgrade imageio-ffmpeg
```

### The speech sounds too fast or some text is shortened
The program prioritizes avoiding speech overlap between segments. It tries faster rates and shorter versions of long lines. Use 8–10 second segments, or adjust the prompt in `commentary_utils.py` to request even shorter sentences.

## 8. Suggested project explanation for a demo

> My project generates cricket commentary locally from a cricket video. OpenCV samples a few frames from timestamped segments. A pretrained Qwen2.5-VL model running with Ollama describes each segment and creates a short commentary line. I use offline text-to-speech to produce individual speech clips, place them at the matching segment timestamps on a full-length audio timeline, and use FFmpeg to embed this audio in a new MP4. The output video plays with synchronized commentary, and the app also displays a timestamped transcript and exports WAV, SRT, TXT, and JSON files. The system needs no API keys, but it is a demo: it uses sampled frames and cannot reliably infer every cricket event.

## 9. Important limitations

- This version replaces the source video's original audio with generated commentary. Crowd sound and original speech are not retained.
- Silence is expected between commentary lines; the complete audio track still spans the video's duration.
- Transcript timestamps identify commentary segments, and SRT captions are timed to the generated speech clips.
- The transcript is shown beside the player, but text is not highlighted live as the video plays.
- A pretrained general vision model may misinterpret cricket actions. Do not claim reliable score reading, ball tracking, player identification, or wicket detection unless those capabilities are separately implemented and tested.
