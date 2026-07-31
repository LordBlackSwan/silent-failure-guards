"""Part 1 — output failures. Atlas sections 1.1–1.5.

Each test has two halves:
  * `test_..._silent`   — shows the failure passing undetected (the bug)
  * `test_..._caught`   — shows the guard catching it (the fix)

No API key, no network. Fake responses reproduce real API shapes.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guards import (  # noqa: E402
    EmptyRequiredField, ModelRefusal, OutputFormatError, TruncatedOutput,
    UngroundedValue, check_finish_reason, detect_refusal, parse_json_strict,
    require_enum, require_fields, verify_grounded,
)


def fake_response(content, finish_reason="stop"):
    """Minimal OpenAI-shaped response."""
    return {"choices": [{"message": {"content": content},
                         "finish_reason": finish_reason}]}


# ---------------------------------------------------------------- 1.1 empty-success

def test_empty_success_passes_a_shape_check():
    """The bug: `{}` is a valid dict, so a type check sees nothing wrong."""
    result = {}
    assert isinstance(result, dict)          # passes — and the record is useless


def test_empty_success_caught():
    with pytest.raises(EmptyRequiredField, match="name"):
        require_fields({}, ("name", "email"))


def test_empty_string_is_a_failure_not_a_value():
    """A present-but-empty field is the harder case — `in` checks miss it."""
    data = {"name": "", "email": "a@b.com"}
    assert "name" in data                    # passes
    with pytest.raises(EmptyRequiredField):
        require_fields(data, ("name", "email"))


def test_populated_record_passes():
    data = {"name": "Acme", "email": "a@b.com"}
    assert require_fields(data, ("name", "email")) is data


# ---------------------------------------------------------------- 1.2 format drift

def test_format_drift_silent_with_permissive_fallback():
    """The bug: the fallback yields wrong data with no error raised."""
    raw = "Sure! Here's the JSON you asked for: {'name': 'Acme'}"   # single quotes

    def best_effort(text):
        return {"name": text.split("'name': '")[1].split("'")[0]} if "'name'" in text else {}

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = best_effort(raw)              # silent failure lives here

    assert data == {"name": "Acme"}           # "worked" — by luck, this time


def test_format_drift_caught():
    raw = "Sure! Here's the JSON: {'name': 'Acme'}"
    with pytest.raises(OutputFormatError, match="unparseable"):
        parse_json_strict(raw)


def test_markdown_fencing_is_handled():
    """Fenced JSON is near-universal, so stripping one fence layer is not laxity."""
    assert parse_json_strict('```json\n{"name": "Acme"}\n```') == {"name": "Acme"}


def test_empty_output_raises():
    with pytest.raises(OutputFormatError, match="empty"):
        parse_json_strict("   ")


def test_none_output_raises():
    with pytest.raises(OutputFormatError, match="None"):
        parse_json_strict(None)


# ---------------------------------------------------------------- 1.3 fabrication

SOURCE = "Contact Acme Corp on 03 9412 7788 or at hello@acme.example."


def test_fabricated_value_passes_every_structural_check():
    """The bug: a correctly-formatted invented value is indistinguishable."""
    fabricated = "03 9999 1234"
    assert len(fabricated.replace(" ", "")) == 10     # right length
    assert fabricated.replace(" ", "").isdigit()      # right type
    assert fabricated not in SOURCE                   # and completely invented


def test_fabricated_value_caught():
    with pytest.raises(UngroundedValue, match="does not appear"):
        verify_grounded("03 9999 1234", SOURCE)


def test_real_value_passes():
    assert verify_grounded("03 9412 7788", SOURCE) == "03 9412 7788"


def test_grounding_tolerates_whitespace_and_case():
    assert verify_grounded("ACME   CORP", SOURCE) == "ACME   CORP"


def test_absent_values_are_not_treated_as_fabrication():
    """A genuinely missing value is a different failure — don't conflate them."""
    assert verify_grounded(None, SOURCE) is None
    assert verify_grounded("", SOURCE) == ""


# ---------------------------------------------------------------- 1.4 truncation

def test_truncated_output_looks_complete():
    """The bug: the prefix is valid; a short answer looks like a short input."""
    resp = fake_response('{"summary": "The company repor', finish_reason="length")
    content = resp["choices"][0]["message"]["content"]
    assert isinstance(content, str) and len(content) > 0     # every check passes


def test_truncation_caught():
    resp = fake_response('{"summary": "The company repor', finish_reason="length")
    with pytest.raises(TruncatedOutput, match="length"):
        check_finish_reason(resp)


def test_complete_generation_passes():
    check_finish_reason(fake_response('{"summary": "ok"}', finish_reason="stop"))


def test_anthropic_shape_supported():
    check_finish_reason({"stop_reason": "end_turn"})
    with pytest.raises(TruncatedOutput):
        check_finish_reason({"stop_reason": "max_tokens"})


def test_missing_finish_reason_fails_closed():
    """No finish_reason means we cannot confirm completion — so we don't."""
    with pytest.raises(TruncatedOutput, match="no finish_reason"):
        check_finish_reason({"choices": [{"message": {"content": "hi"}}]})


# ---------------------------------------------------------------- 1.5 refusal

def test_refusal_passes_as_content():
    """The bug: a refusal is a well-formed string of plausible length."""
    refusal = "I'm sorry, I can't help with that request."
    assert isinstance(refusal, str) and len(refusal) > 10     # stored as the summary


@pytest.mark.parametrize("text", [
    "I'm sorry, I can't help with that request.",
    "I cannot provide that information.",
    "I don't have enough information to answer.",
    "As an AI language model, I am unable to assist.",
    "Unable to comply with this request.",
])
def test_refusals_caught(text):
    with pytest.raises(ModelRefusal):
        detect_refusal(text)


def test_genuine_content_is_not_flagged():
    detect_refusal("Acme Corp reported revenue growth of 12% in Q2.")
    detect_refusal("")
    detect_refusal(None)


def test_enum_constrains_classification_output():
    assert require_enum("positive", ("positive", "neutral", "negative")) == "positive"
    with pytest.raises(OutputFormatError, match="not in allowed"):
        require_enum(
            "The sentiment here seems broadly positive, though...",
            ("positive", "neutral", "negative"),
        )
