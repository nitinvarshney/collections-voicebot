"""Mumbai Bank collections voicebot, v1: browser mic -> STT -> LLM -> TTS -> speaker."""

import os
from pathlib import Path

from dotenv import load_dotenv
from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.utils import create_transport
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import TransportParams
from pipecat.workers.runner import WorkerRunner

from outcome import record_outcome, record_outcome_tool
from recorder import create_recorder, save_transcript

load_dotenv()  # reads the keys from .env

# Pick the version with:  $env:BOT_VERSION="v2"   (PowerShell). Default is v1.
VERSION = os.getenv("BOT_VERSION", "v1")
# v1 is the bank's prompt unchanged, plus one line so that outcomes can be captured.
SYSTEM_PROMPT = Path(f"prompts/{VERSION}.txt").read_text(encoding="utf-8")
if VERSION == "v1":
    SYSTEM_PROMPT += "\nBefore ending the call, record the result with the record_outcome function."
# A fixed opening line (v2 onwards) is spoken directly, so the LLM cannot get it wrong.
OPENING_FILE = Path(f"prompts/{VERSION}_opening.txt")
OPENING = OPENING_FILE.read_text(encoding="utf-8") if OPENING_FILE.exists() else None


async def bot(runner_args):
    """Pipecat calls this each time you press Connect in the browser."""
    transport = await create_transport(
        runner_args,
        {"webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True)},
    )

    # Speech to text. "multi" handles Hindi-English mixing.
    stt = DeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        mip_opt_out=True,  # do not use our audio for model training
        settings=DeepgramSTTService.Settings(model="nova-3", language="multi"),
    )
    # The brain.
    llm = GoogleLLMService(
        api_key=os.environ["GOOGLE_API_KEY"],
        settings=GoogleLLMService.Settings(
            model="gemini-3.5-flash-lite", system_instruction=SYSTEM_PROMPT
        ),
    )
    llm.register_function("record_outcome", record_outcome)
    # Text to speech with an Indian English voice.
    tts = SarvamTTSService(
        api_key=os.environ["SARVAM_API_KEY"],
        settings=SarvamTTSService.Settings(
            model=os.getenv("BOT_TTS_MODEL", "bulbul:v3"),
            voice=os.getenv("BOT_VOICE", "kavya"),
            language=Language.EN_IN,
        ),
    )

    # The context is the conversation memory. The two aggregators add to it.
    context = LLMContext(tools=ToolsSchema(standard_tools=[record_outcome_tool]))
    user_turns, bot_turns = LLMContextAggregatorPair(
        context,
        # VAD detects when the customer starts and stops speaking.
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    audio_recorder, call_name = create_recorder(VERSION)

    # Audio and text flow through these steps in order.
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_turns,
            llm,
            tts,
            transport.output(),
            audio_recorder,
            bot_turns,
        ]
    )
    worker = PipelineWorker(
        pipeline, params=PipelineParams(enable_metrics=True)  # logs response times
    )

    @transport.event_handler("on_client_connected")
    async def on_connected(transport, client):
        # It is an outbound call, so the bot speaks first.
        context.add_message({"role": "user", "content": "(The customer has picked up the call.)"})
        if OPENING:
            await worker.queue_frames([TTSSpeakFrame(OPENING)])  # saved to history too
        else:
            await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_disconnected(transport, client):
        await worker.cancel()

    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)
    await runner.run()  # waits here until the call ends
    save_transcript(context, call_name)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
