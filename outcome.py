"""Defines the call outcome, checks it, and sends the clean record to the webhook (our CRM stand-in)."""

import asyncio
import os
from datetime import datetime, timezone

import requests
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema

# The only fields each outcome type may carry. Anything else the LLM adds is dropped.
FIELDS_BY_OUTCOME = {
    "promise_to_pay": ["date", "amount"],
    "already_paid": ["date", "mode"],
    "callback_request": ["time", "reason"],
    "transfer_to_human": ["reason"],
}
# A reason is only allowed for callbacks and transfers, and only from these lists.
REASONS_BY_OUTCOME = {
    "callback_request": ["waiver_requested", "asked_to_call_later", "no_commitment",
                         "third_party", "doubts_call_genuine"],
    "transfer_to_human": ["abuse", "medical", "job_loss", "dispute"],
}
ALL_REASONS = sorted({r for reasons in REASONS_BY_OUTCOME.values() for r in reasons})

# Only these fields may honestly be "not provided" (customer left or refused).
# Everything else needs a real value the customer gave.
NOT_PROVIDED = "not provided"
CAN_BE_NOT_PROVIDED = {"callback_request": ["time"]}
# Placeholders a model uses to get past a check. "anytime" is allowed because
# real customers say it ("call me anytime").
PLACEHOLDERS = {"later", "soon", "unspecified", "unknown", "n/a", "na", "none", "tbd",
                "not specified", "-", "?", "default"}

# This is what the LLM sees. It decides when and how to call the function.
record_outcome_tool = FunctionSchema(
    name="record_outcome",
    description=(
        "Record the final result of the call. Call it once, before saying goodbye. "
        "Only fill the fields that belong to the chosen outcome."
    ),
    properties={
        "outcome": {
            "type": "string",
            "enum": ["promise_to_pay", "already_paid", "callback_request", "transfer_to_human"],
        },
        "date": {"type": "string",
                 "description": "promise_to_pay or already_paid only. The date as the customer said it"},
        "amount": {"type": "string",
                   "description": "promise_to_pay only. The amount the customer will pay, as said"},
        "mode": {"type": "string",
                 "description": "already_paid only. The payment mode the customer named. Never guess"},
        "time": {"type": "string",
                 "description": "callback_request only. Callback time as the customer said it, or 'not provided'"},
        "reason": {"type": "string", "enum": ALL_REASONS,
                   "description": "callback_request or transfer_to_human only. Never use it for promise_to_pay or already_paid"},
    },
    required=["outcome"],
)


def _clean(value):
    return str(value or "").strip()


def check_outcome(arguments):
    """Validates an outcome.

    Returns (answer_for_the_llm, clean_record). The clean record is None when
    the outcome is rejected. Fields that do not belong to the outcome are dropped.
    """
    outcome = arguments.get("outcome")
    if outcome not in FIELDS_BY_OUTCOME:
        return {"status": "error", "instruction": "Choose a valid outcome."}, None

    record = {"outcome": outcome}
    problems = []
    for field in FIELDS_BY_OUTCOME[outcome]:
        value = _clean(arguments.get(field))
        low = value.lower()
        if field == "reason":
            low = low.replace(" ", "_")
            if low not in REASONS_BY_OUTCOME[outcome]:
                problems.append(f"reason (choose one of: {', '.join(REASONS_BY_OUTCOME[outcome])})")
            else:
                record["reason"] = low
            continue
        if low == NOT_PROVIDED:
            if field in CAN_BE_NOT_PROVIDED.get(outcome, []):
                record[field] = NOT_PROVIDED
            else:
                problems.append(field)
        elif not value or low in PLACEHOLDERS:
            problems.append(field)
        else:
            record[field] = value

    if problems:
        return {
            "status": "error",
            "problems": problems,
            "instruction": (
                "Do not guess. Ask the customer once for the missing details. If they have "
                f"already said goodbye or refused, use exactly '{NOT_PROVIDED}' (allowed only for "
                "callback time). If a promise or payment report lacks real details the customer will "
                "not give, record callback_request with reason 'no_commitment' instead."
            ),
        }, None
    return {"status": "saved"}, record


async def record_outcome(params):
    """Runs when the LLM calls record_outcome."""
    answer, record = check_outcome(params.arguments)
    if record is None:  # nothing is saved; the LLM must fix it
        await params.result_callback(answer)
        return
    payload = {**record, "recorded_at": datetime.now(timezone.utc).isoformat()}
    logger.info(f"OUTCOME: {payload}")
    try:
        # Run the web request in a side thread so the audio does not freeze.
        response = await asyncio.to_thread(
            requests.post, os.environ["WEBHOOK_URL"], json=payload, timeout=5
        )
        response.raise_for_status()
        await params.result_callback({"status": "saved"})
    except requests.RequestException as error:
        logger.error(f"Webhook failed: {error}")
        await params.result_callback({"status": "failed"})
