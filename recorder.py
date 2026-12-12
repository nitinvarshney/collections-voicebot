"""Saves each call's audio (.wav) and conversation (.txt) in the recordings folder."""

import json
import wave
from datetime import datetime
from pathlib import Path

from loguru import logger
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor


def create_recorder(version):
    """Returns the audio recorder and the file path (without extension) for this call."""
    Path("recordings").mkdir(exist_ok=True)
    call_name = Path("recordings") / f"{version}_{datetime.now():%Y%m%d_%H%M%S}"

    # Records customer and bot together, from start to hang-up.
    audio_recorder = AudioBufferProcessor(auto_start_recording=True)

    @audio_recorder.event_handler("on_audio_data")
    async def save_audio(recorder, audio, sample_rate, num_channels):
        with wave.open(f"{call_name}.wav", "wb") as file:
            file.setnchannels(num_channels)
            file.setsampwidth(2)  # 16-bit audio
            file.setframerate(sample_rate)
            file.writeframes(audio)
        logger.info(f"Audio saved: {call_name}.wav")

    return audio_recorder, call_name


def save_transcript(context, call_name):
    """Writes who said what, including the outcome function call."""
    lines = []
    for message in context.get_messages():
        if not isinstance(message, dict):
            continue  # skip Gemini's internal bookkeeping
        if message.get("tool_calls"):
            for call in message["tool_calls"]:
                lines.append(f"FUNCTION CALL: {json.dumps(call['function'])}")
        elif message.get("content"):
            speaker = {"user": "CUSTOMER", "assistant": "BOT"}.get(message["role"], "SYSTEM")
            lines.append(f"{speaker}: {message['content']}")
    Path(f"{call_name}.txt").write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Transcript saved: {call_name}.txt")
