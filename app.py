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
