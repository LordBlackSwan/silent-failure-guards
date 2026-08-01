# Silent Failure Guards

**Drop-in guards against the ways LLM pipelines fail while reporting success.**

Zero dependencies. Pure standard library. Copy one file into your project.

```python
from guards import check_finish_reason, parse_json_strict, require_fields

resp = client.chat.completions.create(model="gpt-5.2-2026-04", messages=msgs)

check_finish_reason(resp)                                  # catches silent truncation
data = parse_json_strict(resp.choices[0].message.content)  # no permissive fallback
require_fields(data, ("name", "email"))                    # empty is a failure, not a result
```

---

## The problem

A normal program that breaks throws an exception. An LLM pipeline that breaks returns a
well-formatted, confident, completely wrong answer and logs `status: success`.

That isn't bad luck. It's structural: the failure surface of a language model is
*plausible output*, and plausible output passes every check you'd normally write. Type
checks pass. Schema validation passes. The JSON parses. The number has the right number
of digits.

The result is a shape you'll recognise — something worked in testing, shipped fine, and
six weeks later a number stopped making sense and nobody can say when it started.

## The one idea

> **A step has not succeeded because it did not raise. It has succeeded when something
> independent confirms the intended effect happened.**

| Level | What you have | Trustworthy? |
|---|---|---|
| Self-report | The step says it worked | No — this *is* the failure mode |
| No exception | Nothing raised | No — absence of error isn't evidence of effect |
| Verified | A separate read confirms the effect | **Yes.** This is the bar. |

Most systems sit at level 2 and believe they're at level 3.

---

## What's in the box

**Output guards**
| Function | Catches |
|---|---|
| `check_finish_reason(resp)` | Silent truncation — `max_tokens` hit, partial output looks valid |
| `parse_json_strict(raw)` | Format drift. Strips one markdown fence, never falls back permissively |
| `require_fields(data, fields)` | Empty-success — `{}` and `{"name": ""}` both pass a schema check |
| `verify_grounded(value, source)` | Plausible fabrication — correctly-typed invented values |
| `detect_refusal(text)` | Refusals stored as content ("I'm sorry, I can't…" in your database) |
| `require_enum(value, allowed)` | Free prose in a field that should hold one of three values |

**Control-flow guards**
| Function | Catches |
|---|---|
| `reconcile_batch(sent, done)` | "The agent said it sent 40 emails. It sent 4." |
| `retry_or_raise(fn)` | Retry wrappers that return a default on exhaustion instead of raising |
| `idempotency_key(*parts)` | Double-sends. Content-derived, stable across processes |
| `UNKNOWN` | Auth failure reading as "no new records" — for weeks |

**Agent guards**
| Function | Catches |
|---|---|
| `verify_completion(verifier)` | Self-reported completion. The agent is the least reliable witness to its own success |
| `reconcile_tool_calls(claimed, executed)` | Tool calls the agent narrated but never made |
| `evidence_confidence(checks)` | Asking a model how confident it is — that number is generated text |
| `loop_result(reason, n)` | "The loop stopped" being read as "the goal was met" |

Every guard raises a subclass of `SilentFailure`, so you can catch the family:

```python
from guards import SilentFailure

try:
    run_pipeline()
except SilentFailure as e:
    alert(f"pipeline failed loudly for once: {e}")
```

---

## Two guards worth explaining

**`UNKNOWN` — because `empty` and `unavailable` are not the same thing.**

A token expires, the API 401s, a wrapper turns it into `[]`, and your pipeline reports
"no new records" indefinitely. Nobody investigates a zero.

```python
UNKNOWN != []      # forces callers to handle it
bool(UNKNOWN)      # False — existing `if not result:` guards still work
```

**`evidence_confidence` — because self-reported confidence is generated text.**

```python
confidence = ask_model("how confident are you, 0-1?")   # zero information

confidence = evidence_confidence({                       # actual information
    "grounded_in_source": verify_grounded(value, source),
    "schema_valid": validate(value),
    "cross_check_agrees": second_source(value),
})
```

No checks means `0.0`, never an optimistic default.

---

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

**75 tests, no API key, no network, under a second.** The 15 modes in Parts 1 to 3 appear
twice: a `_silent` test showing the failure pass undetected, and a `_caught` test showing
the guard stop it. Reading the pairs is the fastest way to understand what these actually
prevent.

The 4 observability modes in Part 4 have tests as well, but those demonstrate the
technique rather than call a guard, because there is no guard to call. You cannot library
your way out of nobody reading the alerts.

## Requirements

Python 3.9+. `pytest` only for the tests. Nothing else, ever.

The patterns are language-agnostic — the same failures happen in TypeScript, Go, and
n8n/Make/Zapier workflows. Only the examples are Python.

---

## Where this came from

I build an autonomous agent called **Apollo** — Claude Code driving an Obsidian vault as
long-term memory, with governance plugins that stop it lying to me about what it did.
These guards are extracted from that.

In one day of shipping, five of these fired for real:

- A file upload API returned `success: true` and attached nothing
- A publish call returned `success: true` three times and left the product unpublished
- A batch "completed" having processed a fraction of its input
- A diagnostic I wrote reported "0 files" for a field that wasn't in the payload at all
- An idempotency key in *this library* collided `None` with `""` — caught by its own tests

The last one is the point. The tool that catches silent failures had a silent failure,
and the tests found it.

**Longer writeup:** [LLM pipelines fail silently by default](https://dev.to/vexithon/llm-pipelines-fail-silently-by-default-1klo)

**The full catalogue** — 19 failure modes across output, control flow, agents and
observability, each with why it hides, how to catch it, plus a 15-minute self-audit and
a per-call/per-step/per-agent checklist: [The Silent Failure
Atlas](https://vexithon.gumroad.com/l/fbmkxq).

The code here is free forever. If it catches something in your pipeline, open an issue
and tell me what — I'd genuinely like to know which of these bite hardest in the wild.

## Licence

MIT. Use it anywhere, commercial or not, no attribution required.
