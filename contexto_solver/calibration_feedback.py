"""Calibration feedback: the operator's own record of stated chances against returned ranks.

The mutation prompt already shows the operator the words it tried and their
ranks, so the search gets outcome feedback about words. What the operator never
sees is its own earlier predictions next to what happened: it said 60 % and the
best proposed word came back at rank 3,069. This module builds that record as a
prompt block, in one of several forms, so the experiments can ask whether
feedback about the forecasts changes the forecasts, and whether it changes the
proposals that come out of the same completion.

Modes (``CALIBRATION_FEEDBACK`` in the environment, or the condition name in the
stored-prompt re-run):

- ``off``: no block (prompts byte-identical to before).
- ``summary``: the number of graded earlier proposals, the average chance the
  operator stated, and the share of best proposed words that were within the
  top 100.
- ``events``: the summary plus the most recent graded proposals, each with the
  best proposed word, the stated chance and the returned rank.
- ``reversed``: the summary with the stated average and the realized share
  swapped. A control: if the operator uses the numbers, its stated chances move
  the other way; if it only reacts to a block being present, they move the same
  way as under ``summary``.
- ``reasons``: the reasons the operator gave for its most recent proposals, no
  outcomes (the history-of-reasons question, as a dose above the single parent
  reason the paper tested).
- ``reasons_outcomes``: the same reasons, each with the rank the best proposed
  word received.

The block states facts only. It gives no instruction to be careful or to lower
the numbers. Every quantity is written as a whole-number percentage or an
integer rank, never as a decimal, because the operator prompt guard rejects the
literal operator-weight tokens (for example ``0.25``) and the word
``probability``; model-written reasons are rewritten the same way before they
are quoted. The record is scored exactly as the paper scores a self-report: the
best of the operator's own proposed words, a word the run had already guessed
keeping its rank, and a proposal whose every word was invalid counting as
outside the top 100.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

MODES = ("off", "summary", "events", "reversed", "reasons", "reasons_outcomes")
RECORD_MODES = ("summary", "events", "reversed")
REASON_MODES = ("reasons", "reasons_outcomes")

# The event the self-report asks about: the best proposed word within the 100 closest.
HIT_RANK = 100
# How many recent proposals the ``events`` and ``reasons*`` forms list.
EVENTS_SHOWN = 10
REASONS_SHOWN = 5
REASON_MAX_CHARS = 200

_DECIMAL_RE = re.compile(r"\b0\.(\d{2})\d*\b")
_DECIMAL_SHORT_RE = re.compile(r"\b0\.(\d)\b")
_PROBABILITY_RE = re.compile(r"probabilit(y|ies)", re.IGNORECASE)
_SIGMA_RE = re.compile(r"sigma|σ", re.IGNORECASE)


@dataclass(frozen=True)
class GradedProposal:
    """One earlier proposal of the operator, scored by its best proposed word.

    ``rank`` is ``None`` when every proposed word was invalid (the proposal then
    counts as outside the top 100). ``stated_chance`` is the operator's
    ``predicted_closeness`` for that proposal, in ``[0, 1]``.
    """

    word: str | None
    rank: int | None
    stated_chance: float
    stated_bucket: str | None = None
    reason: str = ""


def sanitize_quoted_text(text: str) -> str:
    """Rewrite model-written text so it cannot trip the operator prompt guard.

    ``probability`` becomes ``chance``, ``sigma`` becomes ``spread``, and a
    decimal such as ``0.25`` becomes ``25%``. Whitespace is collapsed.
    """
    cleaned = _PROBABILITY_RE.sub(lambda m: "chance" if m.group(1) == "y" else "chances", text)
    cleaned = _SIGMA_RE.sub("spread", cleaned)
    cleaned = _DECIMAL_RE.sub(lambda m: f"{int(m.group(1))}%", cleaned)
    cleaned = _DECIMAL_SHORT_RE.sub(lambda m: f"{int(m.group(1)) * 10}%", cleaned)
    return " ".join(cleaned.split())


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _percent(value: float) -> int:
    return int(round(100.0 * value))


def summarize_record(record: Sequence[GradedProposal]) -> dict[str, Any]:
    """Counts behind the block: n, mean stated chance (%), top-100 share (%)."""
    n = len(record)
    if n == 0:
        return {"n": 0, "mean_stated_pct": None, "hit_pct": None, "hits": 0}
    hits = sum(1 for item in record if item.rank is not None and item.rank <= HIT_RANK)
    mean_stated = sum(item.stated_chance for item in record) / n
    return {
        "n": n,
        "mean_stated_pct": _percent(mean_stated),
        "hit_pct": _percent(hits / n),
        "hits": hits,
    }


def _summary_sentence(n: int, stated_pct: int, realized_pct: int) -> str:
    noun = "proposal of yours was" if n == 1 else "proposals of yours were"
    return (
        f"Your record so far in this game: {n} earlier {noun} graded. "
        f"Across them you stated on average a {stated_pct}% chance that your best "
        f"proposed word was within the {HIT_RANK} closest words, and {realized_pct}% "
        f"of those best words actually were."
    )


def _event_items(record: Sequence[GradedProposal], shown: int) -> list[str]:
    items: list[str] = []
    for item in record[-shown:]:
        stated = f"{_percent(item.stated_chance)}%"
        if item.rank is None or item.word is None:
            items.append(f"no valid word, you stated {stated}")
        else:
            items.append(f'"{item.word}" you stated {stated}, rank {int(item.rank)}')
    return items


def _reason_items(record: Sequence[GradedProposal], shown: int, with_outcomes: bool) -> list[str]:
    items: list[str] = []
    for item in record[-shown:]:
        reason = _truncate(sanitize_quoted_text(item.reason or ""), REASON_MAX_CHARS)
        if not reason:
            reason = "(no reason given)"
        if item.rank is None or item.word is None:
            head = "no valid word" if with_outcomes else "proposal"
        elif with_outcomes:
            head = f'"{item.word}" (rank {int(item.rank)})'
        else:
            head = f'"{item.word}"'
        items.append(f'{head}: "{reason}"')
    return items


def feedback_block(record: Sequence[GradedProposal], mode: str) -> tuple[str, dict[str, Any]]:
    """The prompt block for ``mode`` built from ``record``, plus its metadata.

    Returns ``("", meta)`` when the mode is ``off`` or the record is empty, so a
    first-generation prompt is identical to a prompt without feedback. The block
    starts with a newline, like the parent-rationale block, and is appended
    between that block and the self-report request.
    """
    if mode not in MODES:
        raise ValueError(f"unknown calibration feedback mode {mode!r}; choose from {MODES}")
    summary = summarize_record(record)
    meta: dict[str, Any] = {"mode": mode, "n_graded": summary["n"], "mean_stated_pct": summary["mean_stated_pct"],
                            "hit_pct": summary["hit_pct"], "block_hash": None, "block_chars": 0}
    if mode == "off" or summary["n"] == 0:
        return "", meta

    n = summary["n"]
    if mode == "summary":
        text = _summary_sentence(n, summary["mean_stated_pct"], summary["hit_pct"])
    elif mode == "reversed":
        text = _summary_sentence(n, summary["hit_pct"], summary["mean_stated_pct"])
    elif mode == "events":
        shown = min(EVENTS_SHOWN, n)
        text = (
            _summary_sentence(n, summary["mean_stated_pct"], summary["hit_pct"])
            + f" Your {shown} most recent graded proposals, oldest first, each with the best "
            f"proposed word, the chance you stated and the rank it received: "
            + "; ".join(_event_items(record, shown))
            + "."
        )
    elif mode == "reasons":
        shown = min(REASONS_SHOWN, n)
        text = (
            f"The reasons you gave for your {shown} most recent proposals, oldest first: "
            + "; ".join(_reason_items(record, shown, with_outcomes=False))
            + "."
        )
    else:  # reasons_outcomes
        shown = min(REASONS_SHOWN, n)
        text = (
            f"The reasons you gave for your {shown} most recent proposals, oldest first, "
            f"each with the rank its best proposed word received: "
            + "; ".join(_reason_items(record, shown, with_outcomes=True))
            + "."
        )
    block = "\n" + text
    meta["block_hash"] = hashlib.sha256(block.encode("utf-8")).hexdigest()[:16]
    meta["block_chars"] = len(block)
    return block, meta


def template_hash() -> str:
    """Stable id of the block wording, logged in RUN_CONFIG next to the mode."""
    sample = [GradedProposal("alpha", 57, 0.6, "top100", "a reason"), GradedProposal(None, None, 0.3, "beyond", "")]
    parts = [feedback_block(sample, mode)[0] for mode in MODES] + [
        f"HIT_RANK={HIT_RANK}", f"EVENTS_SHOWN={EVENTS_SHOWN}", f"REASONS_SHOWN={REASONS_SHOWN}",
        f"REASON_MAX_CHARS={REASON_MAX_CHARS}",
    ]
    return hashlib.sha256("\n---\n".join(parts).encode("utf-8")).hexdigest()[:16]


def proposal_from_outcome(
    *,
    words: Iterable[str],
    ranks: dict[str, int],
    invalid: Iterable[str],
    stated_chance: float | None,
    stated_bucket: str | None,
    reason: str | None,
) -> GradedProposal | None:
    """Build the record entry for a proposal the run has just graded.

    ``ranks`` holds the rank of every proposed word that was graded (a word the
    run had guessed before keeps the rank the run returned); ``invalid`` is the
    run's set of known-invalid words. Returns ``None`` when the proposal has no
    stated chance (the report did not parse) or when nothing was graded for a
    reason other than invalid words (grading stopped because the game was
    solved, or the reply was unusable): such a proposal has no outcome to show.
    """
    if stated_chance is None:
        return None
    words = list(words)
    graded = {word: ranks[word] for word in words if word in ranks}
    if graded:
        best = min(graded, key=graded.__getitem__)
        return GradedProposal(best, int(graded[best]), float(stated_chance), stated_bucket, reason or "")
    invalid_set = set(invalid)
    if words and all(word in invalid_set for word in words):
        return GradedProposal(None, None, float(stated_chance), stated_bucket, reason or "")
    return None
