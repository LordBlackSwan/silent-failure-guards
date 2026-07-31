"""Part 3 & 4 — agent and observability failures. Atlas sections 3.1–3.5, 4.1–4.4.

Multi-step agents fail in ways single calls don't.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guards import (  # noqa: E402
    ExitReason, PhantomToolCall, UnverifiedCompletion, evidence_confidence,
    loop_result, reconcile_tool_calls, verify_completion,
)


# ---------------------------------------------------------- 3.1 self-reported completion

def test_self_report_accepted_as_completion():
    """The bug: the agent is the least reliable witness to its own success."""
    agent_output = "I've successfully saved all 12 records to the database."
    database_rows = 0                              # reality

    if "successfully" in agent_output:
        marked_done = True                         # on narration alone

    assert marked_done is True
    assert database_rows == 0                      # nothing actually happened


def test_completion_requires_independent_verification():
    database_rows = 0
    with pytest.raises(UnverifiedCompletion, match="verification failed"):
        verify_completion(lambda: database_rows == 12, task="save records")


def test_verified_completion_passes():
    database_rows = 12
    verify_completion(lambda: database_rows == 12, task="save records")


def test_broken_verifier_fails_closed():
    """If the check itself errors, completion is unconfirmed — never assumed."""
    def verifier():
        raise ConnectionError("db unreachable")

    with pytest.raises(UnverifiedCompletion, match="verifier itself failed"):
        verify_completion(verifier, task="save records")


# ---------------------------------------------------------- 3.2 phantom tool calls

def test_narrated_tool_call_believed():
    """The bug: the transcript reads as though the search happened."""
    transcript = "I searched the database and found 3 matches."
    execution_log = []                             # no tool ever ran

    assert "searched" in transcript
    assert execution_log == []


def test_phantom_tool_call_caught():
    with pytest.raises(PhantomToolCall, match="db_search"):
        reconcile_tool_calls(claimed=["db_search"], executed=[])


def test_real_tool_calls_reconcile():
    reconcile_tool_calls(claimed=["db_search", "send_email"],
                         executed=["db_search", "send_email"])


def test_claim_count_must_match_execution_count():
    """Three claimed sends need three real sends — a multiset, not a set."""
    with pytest.raises(PhantomToolCall, match="send_email"):
        reconcile_tool_calls(
            claimed=["send_email", "send_email", "send_email"],
            executed=["send_email"],
        )


def test_extra_executions_are_not_phantom():
    """Executing more than claimed is a different problem, not this one."""
    reconcile_tool_calls(claimed=["db_search"], executed=["db_search", "log_write"])


# ---------------------------------------------------------- 3.3 loop exit

def test_loop_end_read_as_goal_achieved():
    """The bug: 'the loop stopped' and 'the goal was met' become the same thing."""
    iterations, goal_met = 0, False
    while iterations < 10:
        iterations += 1                            # never achieves the goal

    finished = iterations >= 10
    assert finished is True                        # reported as done
    assert goal_met is False                       # reality


def test_exit_reasons_are_distinguishable():
    hit_cap = loop_result(ExitReason.MAX_ITERATIONS, 10)
    assert hit_cap["success"] is False
    assert hit_cap["exit_reason"] == "max_iterations"

    achieved = loop_result(ExitReason.GOAL_MET, 4)
    assert achieved["success"] is True


@pytest.mark.parametrize("reason", [
    ExitReason.MAX_ITERATIONS, ExitReason.ERROR, ExitReason.TIMEOUT,
])
def test_only_goal_met_counts_as_success(reason):
    assert loop_result(reason, 5)["success"] is False


def test_extra_context_is_preserved():
    r = loop_result(ExitReason.ERROR, 2, last_error="rate limited")
    assert r["last_error"] == "rate limited"


# ---------------------------------------------------------- 3.4 context loss

def test_constraint_dropped_from_truncated_history():
    """The lost instruction is usually the safety-relevant one — stated once, early."""
    history = [
        {"role": "system", "content": "Never contact anyone on the do-not-contact list."},
        *[{"role": "user", "content": f"step {i}"} for i in range(50)],
    ]
    truncated = history[-10:]                      # naive window trim

    assert not any("do-not-contact" in m["content"] for m in truncated)


def test_constraints_reasserted_every_iteration():
    HARD_CONSTRAINTS = "Never contact anyone on the do-not-contact list."

    def build_messages(history):
        """Constraints go in the system slot, rebuilt each turn — never in history."""
        return [{"role": "system", "content": HARD_CONSTRAINTS}, *history[-10:]]

    history = [{"role": "user", "content": f"step {i}"} for i in range(50)]
    msgs = build_messages(history)
    assert msgs[0]["content"] == HARD_CONSTRAINTS
    assert len(msgs) == 11


def test_enforcement_in_code_survives_any_prompt_failure():
    """Belt and braces: the real guarantee is code, not a prompt."""
    do_not_contact = {"x@y.com"}

    def send(to):
        if to in do_not_contact:
            raise PermissionError(f"{to} is on the do-not-contact list")
        return "sent"

    assert send("a@b.com") == "sent"
    with pytest.raises(PermissionError):
        send("x@y.com")


# ---------------------------------------------------------- 3.5 confidence inflation

def test_self_reported_confidence_carries_no_information():
    """The bug: it's generated text, uncorrelated with correctness."""
    claimed = 0.95
    actually_correct = False
    assert claimed > 0.9 and actually_correct is False


def test_confidence_derived_from_real_checks():
    assert evidence_confidence({"grounded": True, "schema": True, "cross": True}) == 1.0
    assert evidence_confidence({"grounded": True, "schema": True, "cross": False}) == pytest.approx(2 / 3)
    assert evidence_confidence({"grounded": False, "schema": False}) == 0.0


def test_no_checks_means_zero_confidence():
    """Absence of evidence is never an optimistic default."""
    assert evidence_confidence({}) == 0.0


def test_confidence_gate_blocks_unverified_action():
    BAR = 0.96
    checks = {"grounded": True, "schema": True, "cross_source": False}
    assert evidence_confidence(checks) < BAR       # action does not proceed


# ---------------------------------------------------------- Part 4 observability

def test_error_rate_alert_never_fires_on_a_dead_pipeline():
    """0 errors / 0 attempts = 0% error rate. The alert is structurally silent."""
    processed, errors = 0, 0
    rate = errors / processed if processed else 0.0
    assert rate == 0.0                             # "healthy"


def test_throughput_alert_catches_the_dead_pipeline():
    processed, MIN_EXPECTED = 0, 1
    assert processed < MIN_EXPECTED                # this one fires


def test_heartbeat_detects_absence_of_success():
    """A cron that stops running emits nothing — identical to a system at rest."""
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 7, 30, 12, 0, tzinfo=timezone.utc)
    last_success = now - timedelta(hours=26)
    assert (now - last_success) > timedelta(hours=24)


def test_dashboard_from_self_report_renders_a_lie_in_green():
    pipeline_log = {"status": "success", "records": 40}     # what it claimed
    actual_rows = 4                                        # what happened

    assert pipeline_log["status"] == "success"
    assert pipeline_log["records"] != actual_rows


def test_dashboard_from_independent_read_is_honest():
    def read_actual_rows():
        return 4

    displayed = read_actual_rows()
    assert displayed == 4
