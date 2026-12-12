"""Text-mode version of the bot, for when audio fails (for example in a demo).

Same prompt, same model and same outcome check as the voice bot. You type the
customer's lines instead of speaking. The saved outcome goes to the webhook as usual.

Run:  python text_chat.py        (type "quit" to stop)
Choose a version with:  $env:BOT_VERSION="v1"   (PowerShell). Default is v4.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types

from outcome import check_outcome, record_outcome_tool

load_dotenv()

VERSION = os.getenv("BOT_VERSION", "v4")
MODEL = "gemini-3.5-flash-lite"

system_prompt = Path(f"prompts/{VERSION}.txt").read_text(encoding="utf-8")
if VERSION == "v1":
    system_prompt += "\nBefore ending the call, record the result with the record_outcome function."
opening_file = Path(f"prompts/{VERSION}_opening.txt")
opening = opening_file.read_text(encoding="utf-8-sig").strip() if opening_file.exists() else None

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name=record_outcome_tool.name,
            description=record_outcome_tool.description,
            parameters_json_schema={
                "type": "object",
                "properties": record_outcome_tool.properties,
                "required": record_outcome_tool.required,
            },
        )
    ]
)
config = types.GenerateContentConfig(
    system_instruction=system_prompt,
    tools=[tool],
    thinking_config=types.ThinkingConfig(thinking_level="minimal"),
)

history, log = [], []


def say(text):
    print(f"\nBOT: {text}")
    log.append(f"BOT: {text}")


def send_to_webhook(record):
    payload = {**record, "recorded_at": datetime.now(timezone.utc).isoformat()}
    try:
        requests.post(os.environ["WEBHOOK_URL"], json=payload, timeout=5).raise_for_status()
        print(f"[saved to webhook: {json.dumps(record)}]")
        log.append(f"FUNCTION CALL: record_outcome SAVED {json.dumps(record)}")
    except requests.RequestException as error:
        print(f"[webhook failed: {error}]")


def bot_turn():
    """Gets the bot's reply. The bot may call record_outcome before it speaks."""
    for _ in range(3):
        response = client.models.generate_content(model=MODEL, contents=history, config=config)
        reply = response.candidates[0].content
        if not reply or not reply.parts:
            return
        history.append(reply)
        results = []
        for part in reply.parts:
            if part.text and not part.thought:
                say(part.text.strip())
            if part.function_call:
                call = part.function_call
                answer, record = check_outcome(dict(call.args or {}))
                if record is not None:
                    send_to_webhook(record)
                else:
                    print(f"[outcome rejected: {answer.get('problems')}]")
                    log.append(f"FUNCTION CALL: record_outcome REJECTED {dict(call.args or {})}")
                results.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response=answer
                        )
                    )
                )
        if not results:
            return
        history.append(types.Content(role="user", parts=results))


start = "(The customer has picked up the call.)"
history.append(types.Content(role="user", parts=[types.Part(text=start)]))
if opening:
    history.append(types.Content(role="model", parts=[types.Part(text=opening)]))
    say(opening)
else:
    bot_turn()

while True:
    line = input("\nYOU (customer): ").strip()
    if line.lower() in ("quit", "exit"):
        break
    if not line:
        continue
    log.append(f"CUSTOMER: {line}")
    history.append(types.Content(role="user", parts=[types.Part(text=line)]))
    bot_turn()

Path("recordings").mkdir(exist_ok=True)
name = f"recordings/text_{VERSION}_{datetime.now():%Y%m%d_%H%M%S}.txt"
Path(name).write_text("\n".join(log), encoding="utf-8")
print(f"Transcript saved to {name}")
