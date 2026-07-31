"""Part 2 — control-flow failures. Atlas sections 2.1–2.5.

The pipeline reported completion. It didn't do the work.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from guards import (  # noqa: E402
    UNKNOWN, BatchIncomplete, RetriesExhausted, idempotency_key,
    reconcile_batch, retry_or_raise,
)


# ---------------------------------------------------------- 2.1 swallowed exception

def test_swallowed_exception_reports_success():
    """The bug: written deliberately, by a competent person, for good reasons."""
    items, results, logged = [1, 2, 3], [], []

    for item in items:
        try:
            if item == 2:
                raise ConnectionError("model timeout")
            results.append(item * 10)
        except Exception as e:                    # noqa: BLE001 — the bug, on purpose
            logged.append(str(e))
            results.append(None)

    status = "success"                            # nothing forced otherwise
    assert status == "success"
    assert None in results                        # a hole nobody will see
    assert len(logged) == 1                       # in a log nobody reads


def test_swallowed_exception_caught_by_reconciliation():
    items, processed, failures = [1, 2, 3], 0, []

    for item in items:
        try:
            if item == 2:
                raise ConnectionError("model timeout")
            processed += 1
        except Exception as e:                    # noqa: BLE001
            failures.append((item, str(e)))

    with pytest.raises(BatchIncomplete, match="processed 2 of 3"):
        reconcile_batch(len(items), processed, failures=failures)


def test_explicit_tolerance_is_deliberate_not_accidental():
    """Accepting failures is fine — silently accepting them is not."""
    reconcile_batch(100, 97, tolerance=0.05)      # 3% loss, explicitly allowed
    with pytest.raises(BatchIncomplete):
        reconcile_batch(100, 90, tolerance=0.05)  # 10% exceeds the stated bar


# ---------------------------------------------------------- 2.2 retry exhaustion

def test_retry_returning_default_is_a_silent_failure():
    """The bug: exhaustion yields a value, so the caller proceeds happily."""
    def bad_retry(fn, attempts=3):
        for _ in range(attempts):
            try:
                return fn()
            except Exception:                     # noqa: BLE001
                pass
        return None                               # <-- the silent failure

    result = bad_retry(lambda: (_ for _ in ()).throw(ConnectionError("down")))
    assert result is None                         # indistinguishable from "no data"


def test_retry_exhaustion_raises():
    attempts_made = []

    def always_fails():
        attempts_made.append(1)
        raise ConnectionError("model unavailable")

    with pytest.raises(RetriesExhausted, match="all 3 attempts failed"):
        retry_or_raise(always_fails, attempts=3)
    assert len(attempts_made) == 3


def test_retry_succeeds_on_a_later_attempt():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ConnectionError("transient")
        return "ok"

    assert retry_or_raise(flaky, attempts=3) == "ok"
    assert len(calls) == 3


def test_retry_reports_each_failure():
    seen = []
    with pytest.raises(RetriesExhausted):
        retry_or_raise(
            lambda: (_ for _ in ()).throw(ValueError("nope")),
            attempts=2,
            on_error=lambda n, e: seen.append((n, str(e))),
        )
    assert seen == [(1, "nope"), (2, "nope")]


# ---------------------------------------------------------- 2.3 partial batch

def test_partial_batch_logs_completed():
    """The canonical case: 'the agent said it sent 40 emails. It sent 4.'"""
    to_send, sent = list(range(40)), 0

    for i in to_send:
        if i >= 4:
            break                                 # rate limit; loop just ends
        sent += 1

    assert sent == 4
    assert "completed" == "completed"              # what the job logged


def test_partial_batch_caught():
    with pytest.raises(BatchIncomplete, match="processed 4 of 40"):
        reconcile_batch(40, 4)


def test_double_processing_also_caught():
    """Over-processing is the mirror failure and equally silent."""
    with pytest.raises(BatchIncomplete, match="double-processing"):
        reconcile_batch(10, 12)


def test_zero_of_zero_is_not_a_failure():
    reconcile_batch(0, 0)


def test_zero_processed_from_nonzero_always_raises():
    """An empty run against real input is never acceptable, at any tolerance."""
    with pytest.raises(BatchIncomplete):
        reconcile_batch(50, 0, tolerance=0.99)


# ---------------------------------------------------------- 2.4 auth as empty

def fetch_bad(status):
    """Realistic wrapper that collapses errors into an empty list."""
    return [] if status != 200 else [{"id": 1}]


def fetch_good(status):
    """Same call, but 'unavailable' stays distinct from 'empty'."""
    if status == 401:
        return UNKNOWN
    return [{"id": 1}] if status == 200 else UNKNOWN


def test_auth_failure_reads_as_no_new_data():
    """The bug: this state can persist for weeks and looks entirely normal."""
    assert fetch_bad(401) == []
    assert len(fetch_bad(401)) == 0                # "no new records today"


def test_unknown_is_distinct_from_empty():
    result = fetch_good(401)
    assert result is UNKNOWN
    assert result != []                            # the whole point
    assert not result                              # falsy, so guard clauses still work

    if result is UNKNOWN:
        caught = True                              # forced into an explicit branch
    assert caught


def test_unknown_is_a_stable_singleton():
    from guards import _Unknown
    assert _Unknown() is UNKNOWN
    assert UNKNOWN == UNKNOWN
    assert UNKNOWN != 0 and UNKNOWN != "" and UNKNOWN is not None
    assert len({UNKNOWN, _Unknown()}) == 1         # hashable, dedupes


def test_success_path_unaffected():
    assert fetch_good(200) == [{"id": 1}]


# ---------------------------------------------------------- 2.5 idempotency

def test_retry_double_sends_without_a_key():
    sent = []

    def send(to, body):
        sent.append((to, body))

    send("a@b.com", "hello")
    send("a@b.com", "hello")                       # retry after a timeout
    assert len(sent) == 2                          # charged/emailed twice


def test_idempotency_key_prevents_double_send():
    sent, seen = [], set()

    def send_once(to, body):
        key = idempotency_key("email", to, body)
        if key in seen:
            return False
        seen.add(key)
        sent.append((to, body))
        return True

    assert send_once("a@b.com", "hello") is True
    assert send_once("a@b.com", "hello") is False
    assert len(sent) == 1


def test_key_is_stable_and_content_sensitive():
    assert idempotency_key("email", "a@b.com") == idempotency_key("email", "a@b.com")
    assert idempotency_key("email", "a@b.com") != idempotency_key("email", "c@d.com")


def test_key_distinguishes_none_from_empty_string():
    """Sloppy joining makes these collide, dropping a legitimate second action."""
    assert idempotency_key("x", None, "y") != idempotency_key("x", "", "y")


def test_key_does_not_collide_across_field_boundaries():
    """('ab','c') must not equal ('a','bc') — the separator has to be real."""
    assert idempotency_key("ab", "c") != idempotency_key("a", "bc")
