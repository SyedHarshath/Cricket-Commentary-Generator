import subprocess
import sys
import tempfile
from pathlib import Path

from pydub import AudioSegment

SAMPLE_RATE = 22050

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