"""
guards.py — drop-in guards against silent LLM pipeline failures.

Zero dependencies. Copy this file into your project and import what you need.

Every guard here follows one rule: when it cannot confirm success, it raises or
returns UNKNOWN. No guard ever returns a value that could be mistaken for a
verified result.

    from guards import check_finish_reason, require_fields, parse_json_strict

    resp = client.chat.completions.create(...)
    check_finish_reason(resp)
    data = parse_json_strict(resp.choices[0].message.content)
    require_fields(data, ("name", "email"))
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "SilentFailure", "TruncatedOutput", "OutputFormatError", "EmptyRequiredField",
    "UngroundedValue", "ModelRefusal", "BatchIncomplete", "RetriesExhausted",
    "UnverifiedCompletion", "PhantomToolCall", "UNKNOWN",
    "check_finish_reason", "parse_json_strict", "require_fields", "verify_grounded",
    "detect_refusal", "require_enum", "reconcile_batch", "retry_or_raise",
    "idempotency_key", "verify_completion", "reconcile_tool_calls",
    "evidence_confidence", "ExitReason", "loop_result",
]


# --------------------------------------------------------------------------
# Exceptions — all inherit SilentFailure so you can catch the whole family
# --------------------------------------------------------------------------

class SilentFailure(Exception):
    """Base: a failure that would otherwise have been reported as success."""


class TruncatedOutput(SilentFailure):
    """Generation stopped for a reason other than natural completion."""


class OutputFormatError(SilentFailure):
    """Model output could not be parsed under strict rules."""


class EmptyRequiredField(SilentFailure):
    """A field required for the record to be useful was empty."""


class UngroundedValue(SilentFailure):
    """A value could not be traced to the source text — possible fabrication."""


class ModelRefusal(SilentFailure):
    """The model declined; the refusal was about to be stored as content."""


class BatchIncomplete(SilentFailure):
    """Fewer items were processed than submitted."""


class RetriesExhausted(SilentFailure):
    """All retry attempts failed. Raised instead of returning a default."""


class UnverifiedCompletion(SilentFailure):
    """Completion was self-reported and could not be independently verified."""


class PhantomToolCall(SilentFailure):
    """An agent claimed a tool call that does not appear in the execution log."""


class _Unknown:
    """Sentinel for 'could not determine'. Never equal to empty or zero.

    Distinguishing `unavailable` from `empty` prevents the single most durable
    silent failure: an auth error that reads as 'no new data' for weeks.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:                     # never truthy
        return False

    def __eq__(self, other: object) -> bool:        # only equal to itself
        return other is self

    def __hash__(self) -> int:
        return hash("guards.UNKNOWN")

    def __repr__(self) -> str:
        return "UNKNOWN"


UNKNOWN = _Unknown()


# --------------------------------------------------------------------------
# Part 1 — Output guards
# --------------------------------------------------------------------------

_GOOD_FINISH = {"stop", "end_turn", "stop_sequence"}


def check_finish_reason(response: Any) -> None:
    """Raise unless generation stopped naturally.

    Catches silent truncation — the partial output is always well-formed enough
    to look like a short-but-valid answer. Works with OpenAI- and
    Anthropic-shaped responses, and with plain dicts.
    """
    reason = None

    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if choices:
        first = choices[0]
        reason = getattr(first, "finish_reason", None)
        if reason is None and isinstance(first, dict):
            reason = first.get("finish_reason")

    if reason is None:
        reason = getattr(response, "stop_reason", None)
        if reason is None and isinstance(response, dict):
            reason = response.get("stop_reason")

    if reason is None:
        raise TruncatedOutput(
            "no finish_reason on response — cannot confirm complete generation"
        )
    if reason not in _GOOD_FINISH:
        raise TruncatedOutput(f"generation did not complete: finish_reason={reason!r}")


_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")


def parse_json_strict(raw: str) -> Any:
    """Parse JSON, raising on anything unparseable.

    Strips one layer of markdown fencing (universal in practice) but never
    falls back to a permissive extraction. A permissive fallback converts a
    loud failure into a silent one — that is the bug, not the fix.
    """
    if raw is None:
        raise OutputFormatError("model output was None")
    cleaned = _FENCE.sub("", raw).strip()
    if not cleaned:
        raise OutputFormatError("model output was empty")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise OutputFormatError(
            f"unparseable model output ({e}): {cleaned[:200]!r}"
        ) from e


def require_fields(data: dict, fields: Sequence[str]) -> dict:
    """Raise if any required field is missing or empty.

    Guards empty-success: `{}` and `{"name": ""}` are structurally valid and
    pass schema checks, but the record is useless. Absence of a required value
    is a failure, not a result.
    """
    if not isinstance(data, dict):
        raise EmptyRequiredField(f"expected dict, got {type(data).__name__}")
    missing = [f for f in fields if not data.get(f)]
    if missing:
        raise EmptyRequiredField(f"required fields empty: {missing}")
    return data


def verify_grounded(value: Any, source_text: str, *, normalize: bool = True) -> Any:
    """Raise unless `value` actually appears in the source text.

    The primary defence against plausible fabrication — a correctly-typed,
    correctly-formatted, entirely invented value. Structural validation cannot
    catch this; only comparison against ground truth can.
    """
    if value in (None, "", UNKNOWN):
        return value
    needle, hay = str(value), source_text or ""
    if normalize:
        needle = re.sub(r"\s+", " ", needle).strip().casefold()
        hay = re.sub(r"\s+", " ", hay).casefold()
    if needle not in hay:
        raise UngroundedValue(f"{value!r} does not appear in source text")
    return value


_REFUSAL_PATTERNS = (
    r"\bi (?:can'?t|cannot|am unable to|won'?t)\b",
    r"\bi'?m (?:sorry|unable|not able)\b",
    r"\bi (?:don'?t|do not) have (?:enough|sufficient|access)\b",
    r"\b(?:as an ai|i'?m an ai)\b",
    r"\bunable to (?:assist|help|comply|provide)\b",
    r"\bno information (?:is )?(?:available|provided)\b",
)


def detect_refusal(text: str) -> None:
    """Raise if the output is a refusal about to be stored as content.

    Refusals are well-formed strings of plausible length. Every type and
    schema check passes, and the apology lands in your database.
    """
    if not text:
        return
    head = text[:300].casefold()
    for pat in _REFUSAL_PATTERNS:
        if re.search(pat, head):
            raise ModelRefusal(f"refusal stored as content: {text[:120]!r}")


def require_enum(value: Any, allowed: Iterable[Any]) -> Any:
    """Raise unless value is one of `allowed`.

    Classification outputs must be constrained. Free prose in a field that
    should hold one of three values is a failure the type system won't see.
    """
    allowed = tuple(allowed)
    if value not in allowed:
        raise OutputFormatError(f"{value!r} not in allowed values {allowed}")
    return value


# --------------------------------------------------------------------------
# Part 2 — Control-flow guards
# --------------------------------------------------------------------------

def reconcile_batch(
    submitted: int,
    processed: int,
    *,
    failures: Sequence[Any] = (),
    tolerance: float = 0.0,
) -> None:
    """Raise unless the batch actually processed what it was given.

    Catches "the agent said it sent 40 emails; it sent 4". Counts must
    reconcile as a hard assertion — a completion log is not evidence.

    `tolerance` is the fraction of failures you explicitly accept. The default
    of 0.0 means any shortfall raises; set it deliberately, never by accident.
    """
    if processed > submitted:
        raise BatchIncomplete(
            f"processed {processed} > submitted {submitted} — possible double-processing"
        )
    shortfall = submitted - processed
    if shortfall and (submitted == 0 or shortfall / submitted > tolerance):
        detail = f" failures={list(failures)[:5]}" if failures else ""
        raise BatchIncomplete(
            f"processed {processed} of {submitted} ({shortfall} missing){detail}"
        )


def retry_or_raise(
    fn: Callable[[], Any],
    *,
    attempts: int = 3,
    on_error: Callable[[int, Exception], None] | None = None,
) -> Any:
    """Retry `fn`, re-raising the last error when attempts are exhausted.

    The correct failure behaviour for a retry wrapper. Returning a default on
    exhaustion is a silent failure by construction — the caller receives a
    value and proceeds as though the call worked.
    """
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:                      # noqa: BLE001 — re-raised below
            last = e
            if on_error:
                on_error(i + 1, e)
    raise RetriesExhausted(f"all {attempts} attempts failed: {last}") from last


def idempotency_key(*parts: Any) -> str:
    """Stable key derived from content, for de-duplicating side effects.

    Same inputs always produce the same key, across processes and restarts —
    unlike `hash()`, which is salted per process and will silently let a
    retried send through.

    Parts are type-tagged and separated by a control character, so `None` and
    `""` produce different keys, and `("ab", "c")` cannot collide with
    `("a", "bc")`. Collapsing those cases silently drops legitimate actions.
    """
    tokens = ["\x00N" if p is None else "\x00S" + str(p) for p in parts]
    return hashlib.sha256("\x1f".join(tokens).encode("utf-8")).hexdigest()[:32]


# --------------------------------------------------------------------------
# Part 3 — Agent guards
# --------------------------------------------------------------------------

def verify_completion(verifier: Callable[[], bool], *, task: str = "task") -> None:
    """Raise unless an independent check confirms the task's effect.

    The agent is the least reliable available witness to its own success.
    `verifier` must read real end state — a database row, a file on disk, an
    API response — and must not consult the agent's output.
    """
    try:
        ok = verifier()
    except Exception as e:                          # noqa: BLE001
        raise UnverifiedCompletion(
            f"{task}: verifier itself failed ({e}) — completion unconfirmed"
        ) from e
    if not ok:
        raise UnverifiedCompletion(
            f"{task}: agent reported completion but verification failed"
        )


def reconcile_tool_calls(claimed: Iterable[str], executed: Iterable[str]) -> None:
    """Raise if the agent claimed tool calls that never executed.

    Narration is not evidence. Compare against your real execution log.
    """
    executed_list = list(executed)
    remaining = list(executed_list)
    phantom = []
    for name in claimed:
        if name in remaining:
            remaining.remove(name)                  # multiset: 3 claims need 3 calls
        else:
            phantom.append(name)
    if phantom:
        raise PhantomToolCall(
            f"claimed but not executed: {phantom} (log contained {executed_list})"
        )


def evidence_confidence(checks: dict[str, bool]) -> float:
    """Confidence as the fraction of real checks that passed.

    Replaces asking the model how confident it is — that number is generated
    text, not a calibrated estimate. With no checks, confidence is 0.0, never
    an optimistic default.
    """
    if not checks:
        return 0.0
    return sum(1 for v in checks.values() if v) / len(checks)


class ExitReason:
    """Why an agent loop stopped. Only GOAL_MET is success."""
    GOAL_MET = "goal_met"
    MAX_ITERATIONS = "max_iterations"
    ERROR = "error"
    TIMEOUT = "timeout"


def loop_result(reason: str, iterations: int, **extra: Any) -> dict:
    """Structure an agent loop's outcome so 'stopped' can't read as 'succeeded'.

    `success` is True only for GOAL_MET. Hitting the iteration cap is a
    distinct outcome, and conflating the two is a silent failure.
    """
    return {
        "success": reason == ExitReason.GOAL_MET,
        "exit_reason": reason,
        "iterations": iterations,
        **extra,
    }
