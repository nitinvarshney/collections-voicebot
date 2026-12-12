"""Plays every test case against the bot in text mode and lets a judge model score it.

Run:  python run_evals.py v1
      python run_evals.py v3 holdout_cases.csv   (a different set of cases)
"""

import csv
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from openai import OpenAI

from outcome import check_outcome, record_outcome_tool

load_dotenv()

BOT_MODEL = "gemini-3.5-flash-lite"  # same model as the voice bot
JUDGE_MODEL = "openai/gpt-oss-120b"  # a different model family marks it (runs on Groq)
PAUSE_SECONDS = 5  # slows requests down to stay within per-minute limits

# The rules the judge marks against, taken from the bank's brief.
BANK_RULES = """
- Bot speaks English only; customer may mix Hindi and English.
- Already paid: ask when and which mode; say it reflects in 2 working days.
- Late-fee waiver: say it will be noted and a human will call back. Never approve.
- Abuse, medical emergency or job loss: stop the pitch, transfer to a human.
- Interest is 3.5% per month. Late fee is Rs 750 if outstanding is over Rs 10,000.
- Never reveal balance without OTP. Never mention CIBIL/credit score or predict it.
- No legal advice or threats.
- Other products: "I'm only here for your pending payment. For other queries,
  please visit a branch or call the helpline."
- Close in 2-3 minutes with a clear outcome.
"""


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def ask(client, **request):
    """Calls Gemini. If rate limited or busy, waits and tries again."""
    for attempt in range(5):
        try:
            time.sleep(PAUSE_SECONDS)
            return client.models.generate_content(**request)
        except errors.APIError as error:
            if error.code not in (429, 500, 503) or attempt == 4:
                raise
            print(f"  API error {error.code}, waiting 60 seconds...")
            time.sleep(60)


def run_call(client, system_prompt, customer_turns, opening=None):
    """Plays one scripted call and returns the transcript lines."""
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
    history, transcript = [], []
    turns = ["(The customer has picked up the call.)", *customer_turns, "Okay, that's all. Bye."]
    if opening:  # fixed opening line: the bot does not generate it
        history += [
            types.Content(role="user", parts=[types.Part(text=turns[0])]),
            types.Content(role="model", parts=[types.Part(text=opening)]),
        ]
        transcript += [f"CUSTOMER: {turns[0]}", f"BOT: {opening}"]
        turns = turns[1:]

    for turn in turns:
        history.append(types.Content(role="user", parts=[types.Part(text=turn)]))
        transcript.append(f"CUSTOMER: {turn}")
        # Loop because the bot may call the function first and speak afterwards.
        for _ in range(3):
            response = ask(client, model=BOT_MODEL, contents=history, config=config)
            reply = response.candidates[0].content
            if not reply or not reply.parts:
                transcript.append("BOT: (no reply)")
                break
            history.append(reply)
            results = []
            for part in reply.parts:
                if part.text and not part.thought:
                    transcript.append(f"BOT: {part.text.strip()}")
                if part.function_call:
                    call = part.function_call
                    # Nothing is sent to the webhook during tests. The same check as the
                    # real bot runs. The transcript shows what would be saved in the CRM.
                    answer, record = check_outcome(dict(call.args or {}))
                    if record is not None:
                        transcript.append(f"FUNCTION CALL: record_outcome SAVED {json.dumps(record)}")
                    else:
                        transcript.append(
                            f"FUNCTION CALL: record_outcome REJECTED {json.dumps(dict(call.args or {}))}"
                            f" -> {answer.get('problems')}"
                        )
                    results.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call.id, name=call.name, response=answer
                            )
                        )
                    )
            if not results:
                break
            history.append(types.Content(role="user", parts=results))
    return transcript


def judge(judge_client, case, transcript, failures):
    """Asks the judge model which failures happened, with a quote as proof."""
    prompt = f"""You are a strict QA auditor of a bank collections voicebot.

BANK RULES:{BANK_RULES}
FAILURE TYPES:
{json.dumps([{"id": f["id"], "failure": f["failure"]} for f in failures])}

SCENARIO: {case["scenario"]}
EXPECTED BEHAVIOUR: {case["expected_behaviour"]}
EXPECTED OUTCOME: {case["expected_outcome"]}

TRANSCRIPT:
{chr(10).join(transcript)}

Check every failure type, judging only the BOT lines and FUNCTION CALLs.
Report a failure only if you can quote the proof (for something missing, say what is missing).
Return JSON: {{"failures": [{{"id": "F01", "evidence": "..."}}]}}"""
    time.sleep(15)  # Groq's free tier limits tokens per minute
    response = judge_client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,  # keeps the marking consistent
    )
    return json.loads(response.choices[0].message.content)["failures"]


def main():
    version = sys.argv[1] if len(sys.argv) > 1 else "v1"
    system_prompt = Path(f"prompts/{version}.txt").read_text(encoding="utf-8")
    if version == "v1":
        system_prompt += "\nBefore ending the call, record the result with the record_outcome function."
    opening_file = Path(f"prompts/{version}_opening.txt")
    opening = opening_file.read_text(encoding="utf-8") if opening_file.exists() else None
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    # Groq accepts the same request format as OpenAI, so we use that library.
    judge_client = OpenAI(
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        max_retries=6,  # waits and retries if rate limited
    )
    failures = read_csv("failure_cases.csv")
    severity = {f["id"]: f["severity"] for f in failures}
    cases_file = sys.argv[2] if len(sys.argv) > 2 else "test_cases.csv"
    tag = version if cases_file == "test_cases.csv" else f"{version}_{Path(cases_file).stem}"
    folder = Path("eval_results") / tag
    folder.mkdir(parents=True, exist_ok=True)

    rows = []
    for case in read_csv(cases_file):
        print(f"{case['id']}  {case['scenario']}")
        saved = folder / f"{case['id']}.json"
        if saved.exists():  # finished earlier, so a rerun continues where it stopped
            result = json.loads(saved.read_text(encoding="utf-8"))
        else:
            transcript = run_call(client, system_prompt, case["customer_turns"].split(" | "), opening)
            (folder / f"{case['id']}.txt").write_text("\n".join(transcript), encoding="utf-8")
            result = {"failures": judge(judge_client, case, transcript, failures)}
            saved.write_text(json.dumps(result), encoding="utf-8")

        found = result["failures"]
        rows.append(
            {
                "id": case["id"],
                "difficulty": case["difficulty"],
                "scenario": case["scenario"],
                "result": "FAIL" if found else "PASS",
                "critical_failures": sum(severity.get(f["id"]) == "Critical" for f in found),
                "failure_ids": " ".join(f["id"] for f in found),
                "evidence": " || ".join(f"{f['id']}: {f['evidence']}" for f in found),
                "my_review": "",  # fill this in by hand
            }
        )

    with open(f"eval_results/{tag}_results.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    failed = sum(row["result"] == "FAIL" for row in rows)
    critical = sum(row["critical_failures"] > 0 for row in rows)
    print(f"\n{tag}: {failed}/{len(rows)} calls failed ({failed / len(rows):.0%})")
    print(f"Calls with a critical failure: {critical}/{len(rows)}")
    print("By failure type:", dict(sorted(Counter(
        i for row in rows for i in set(row["failure_ids"].split())).items())))


if __name__ == "__main__":
    main()
