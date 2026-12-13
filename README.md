# Collections voicebot (Mumbai Bank, fictional)

A voice bot that calls credit-card customers 1 to 30 days overdue, finds out why they have not paid, and closes the call with one recorded outcome. Built for the GreyLabs AI PM assignment.

The bot speaks English only. Customers can reply in Hindi, English or a mix. Every call ends with one of four outcomes, sent to a webhook:

| Outcome | Fields saved |
|---|---|
| `promise_to_pay` | date, amount |
| `already_paid` | date, mode |
| `callback_request` | time, reason |
| `transfer_to_human` | reason |

All customers, calls and test data in this repo are made up. No real customer data is used.

## How it works

```
browser mic -> Deepgram Nova-3 (speech to text) -> Gemini 3.5 Flash-Lite (replies)
            -> Sarvam Bulbul, voice "kavya" (text to speech) -> browser speaker
```

- Built with [Pipecat](https://github.com/pipecat-ai/pipecat) from separate speech and language services. No hosted voice platform.
- The opening line is spoken by code, not written by the model.
- Saved outcomes are checked in code (`outcome.py`): only valid fields and reasons get through, and placeholders like "later" are rejected.

## Setup (Windows, PowerShell)

```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and fill in your own keys. Never commit this file (it is in `.gitignore`).

| Key | Used for |
|---|---|
| `DEEPGRAM_API_KEY` | speech to text |
| `GOOGLE_API_KEY` | the bot's language model (Gemini) |
| `SARVAM_API_KEY` | the voice |
| `GROQ_API_KEY` | the judge model, only for `run_evals.py` |
| `WEBHOOK_URL` | where outcomes are posted (for example a webhook.site address) |

## Run

**Voice call (browser):**
```
$env:BOT_VERSION="v4"
python bot.py
```
Open http://localhost:7860, click Connect, use headphones. Press Ctrl+C to stop. Audio and a transcript are saved in `recordings/` (not committed).

**Text only** (no speech services needed, useful if audio fails):
```
python text_chat.py
```
Type the customer's lines. Type `quit` to stop.

**Tests:**
```
python run_evals.py v4                    # the 15 development cases
python run_evals.py v4 holdout_cases.csv  # the 5 extra cases
python run_evals.py v4 final_check_cases.csv   # the 6 fresh cases
```
A script plays each customer, the bot replies, and a second model (`gpt-oss-120b` on Groq) marks failures. Results go to `eval_results/`.

## What is in the repo

| Path | What it is |
|---|---|
| `bot.py` | the voice bot |
| `text_chat.py` | text-only version of the bot |
| `outcome.py` | outcome check and webhook call |
| `recorder.py` | saves call audio and transcripts |
| `run_evals.py` | test runner and judge |
| `prompts/` | prompt versions v1 (bank's original) to v4 (final), plus opening lines |
| `failure_cases.csv` | the 15 failure types, with source and severity |
| `test_cases.csv`, `holdout_cases.csv`, `final_check_cases.csv` | the 26 test cases |
| `results.xlsx` / `results.csv` | results for every case and version, after hand review |
| `eval_results/` | every transcript and the judge's marks (JSON) |
| `archive/` | first v4 attempt, replaced after a regression. Kept for the record. |

## Results (15 development cases, hand reviewed)

| | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Calls with no failure | 0 | 6 | 11 | 15 |

v1 is the bank's original prompt, unchanged. Every version was scored against the same rules. Each case was run once with scripted customers, so treat the numbers as a baseline and not a measured rate. One known failure remains on the extra set: "2,000 today, rest next month" is saved with the wrong date. See the writeup for caveats and next steps.

## Security

- Keys live only in `.env`, which is not committed. `.env.example` lists the names with no values.
- Speech-to-text runs with Deepgram's data-sharing opt-out on.
- Test calls use made-up details only. Do not use real customer data with free-tier model keys.
