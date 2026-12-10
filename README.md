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
ollama pull qwen2.5vl:7b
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
