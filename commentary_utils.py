import json

import ollama

MODEL_NAME = "qwen2.5vl:7b"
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
    
    if not frames:
        return "No readable frames were available.", "Play continues on the cricket field."

    prompt = build_prompt(start, end, len(frames), user_context)
    images = [frame["jpeg"] for frame in frames]
    options = {"temperature": 0.3, "num_predict": 120, "num_ctx": 4096}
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
    total_ms = max(0, int(round(float(seconds) * 1000)))
    hours = total_ms // 3_600_000
    minutes = (total_ms % 3_600_000) // 60_000
    seconds_part = (total_ms % 60_000) // 1000
    milliseconds = total_ms % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d},{milliseconds:03d}"


def build_srt(segments):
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