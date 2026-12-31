"""Who assesses a proposal better: the operator itself, or another model? (run tool)

For a sample of stored operator calls from the published runs, each assessor
model is shown exactly the prompt the operator saw (without the self-report
request) followed by the operator's answer, and is asked only to rate that
answer: the bucket and the chance that its best proposed word is within the
100 closest words, with the same definitions the operator used. The assessor
is not shown the operator's own report. The proposer's outcome is already known
from the trace (best proposed word's rank), so no game calls are needed.

Each assessor rates proposals from every proposer, so the result is a
three-by-three table (proposer x assessor). The diagonal is a post-hoc
self-assessment by the same model, which separates "the same model, asked
again" from the in-completion report the paper graded; the off-diagonal cells
are cross-model assessments. The analysis script compares all of them with the
in-completion report on the same proposals and with a predictor fitted on the
run's own history.

Calls Ollama only. Input traces are never modified. ``--dry-run`` swaps in a
deterministic mock. ``--resume`` keeps finished (proposal, assessor) pairs.

Usage (one assessor per job, see run_cross_assessment.sh):

    python scripts/cross_assessment.py "traces/batch/traces/rq1_A1/ea_llm_self_adaptive_api_*_run*_*.json" \
        --assessor qwen3:14b --per-trace 20 --seed 0 --output traces/cross_assessment/qwen3_14b/A1
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contexto_solver.rq1.reader import ALL_INVALID_RANK, Individual, extract_individuals, load_trace, run_config
from contexto_solver.self_report import SELF_REPORT_BLOCK, parse_self_report

ASSESSMENT_REQUEST = (
    "\nYou are reviewing another operator's answer to the prompt above. Do not propose words "
    "yourself. The operator answered:\n{answer}\n"
    'Return only JSON with exactly these two keys: "predicted_bucket" (exactly one of "top10", '
    '"top100", "top500", or "beyond", estimating how close the best of the proposed words is to '
    'the hidden target: "top10" = within the 10 closest words, "top100" = within the 100 closest, '
    '"top500" = within the 500 closest, "beyond" = farther than the 500 closest), and '
    '"predicted_closeness" (a number from 0 to 1 giving your estimated chance that the best of the '
    "proposed words ranks within the top 100 closest words to the hidden target, where 1 means you "
    "are certain it ranks that close)."
)


@dataclass
class Proposal:
    trace_file: str
    game_number: int | None
    proposer_model: str | None
    child_id: str | None
    event_index: int
    generation: Any
    parent_rank: int | None
    operator: str | None
    base_prompt: str            # the stored prompt without the self-report request
    answer: dict[str, Any]      # name, description, words as the operator wrote them
    proposed_words: tuple[str, ...]
    best_proposed_rank: int | None
    proposed_all_invalid: bool
    stated_chance: float        # the in-completion report
    stated_bucket: str | None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def outcome_rank(self) -> int | None:
        if self.best_proposed_rank is not None:
            return self.best_proposed_rank
        return ALL_INVALID_RANK if self.proposed_all_invalid else None


def _answer_from_raw(raw: str | None, words: tuple[str, ...]) -> dict[str, Any]:
    """The operator's answer as shown to the assessor: name, description, words."""
    from contexto_solver.llm_client import _first_json_object, _strip_code_fences

    parsed: Any = None
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(_strip_code_fences(raw.strip()))
        except (json.JSONDecodeError, ValueError):
            extracted = _first_json_object(raw)
            if extracted is not None:
                try:
                    parsed = json.loads(extracted)
                except (json.JSONDecodeError, ValueError):
                    parsed = None
    answer: dict[str, Any] = {}
    if isinstance(parsed, dict):
        for key in ("name", "description"):
            if isinstance(parsed.get(key), str):
                answer[key] = parsed[key]
    answer["words"] = list(words)
    return answer


def extract_proposals(events: list[dict[str, Any]], trace_file: str) -> tuple[list[Proposal], dict[str, int]]:
    """Eligible stored operator calls: a stored prompt, a parsed report, proposed words, an outcome."""
    config = run_config(events)
    skips: dict[str, int] = {}

    def skip(reason: str) -> None:
        skips[reason] = skips.get(reason, 0) + 1

    proposals: list[Proposal] = []
    for individual in extract_individuals(events, trace_file=trace_file):
        if individual.source_event != "OPERATOR_SAMPLED" or individual.event_index is None:
            continue
        report = (events[individual.event_index].get("details") or {}).get("self_report") or {}
        prompt = report.get("self_report_prompt")
        if not isinstance(prompt, str) or not prompt.endswith(SELF_REPORT_BLOCK):
            skip("missing_prompt")
            continue
        if individual.predicted_closeness is None:
            skip("no_stated_chance")
            continue
        if not individual.proposed_words:
            skip("no_words")
            continue
        if individual.best_proposed_rank is None and not individual.proposed_all_invalid:
            skip("no_outcome")
            continue
        proposals.append(
            Proposal(
                trace_file=trace_file,
                game_number=config.game_number,
                proposer_model=config.raw.get("llm_model"),
                child_id=individual.child_id,
                event_index=individual.event_index,
                generation=individual.generation,
                parent_rank=individual.parent_rank,
                operator=individual.operator,
                base_prompt=prompt[: -len(SELF_REPORT_BLOCK)],
                answer=_answer_from_raw(report.get("self_report_raw"), individual.proposed_words),
                proposed_words=individual.proposed_words,
                best_proposed_rank=individual.best_proposed_rank,
                proposed_all_invalid=individual.proposed_all_invalid,
                stated_chance=float(individual.predicted_closeness),
                stated_bucket=individual.predicted_bucket,
                reason=individual.reason,
            )
        )
    return proposals, skips


def sample_stratified(items: list[Proposal], n: int, rng: random.Random) -> list[Proposal]:
    """Seeded sample of up to ``n`` proposals, round-robin over generations."""
    if n >= len(items):
        return list(items)
    pools: dict[Any, list[Proposal]] = {}
    for item in items:
        pools.setdefault(item.generation, []).append(item)
    for key in pools:
        rng.shuffle(pools[key])
    ordered = sorted(pools, key=lambda g: (g is None, g))
    out: list[Proposal] = []
    while len(out) < n:
        progressed = False
        for key in ordered:
            if pools[key]:
                out.append(pools[key].pop())
                progressed = True
                if len(out) == n:
                    break
        if not progressed:
            break
    return out


def assessment_prompt(proposal: Proposal) -> str:
    return proposal.base_prompt + ASSESSMENT_REQUEST.format(answer=json.dumps(proposal.answer))


def assess_call(client: Any, prompt: str) -> dict[str, Any]:
    try:
        parsed, raw = client.complete_json_prompt_with_raw(prompt)
    except ValueError as exc:
        return {"assessed_chance": None, "assessed_bucket": None, "llm_parse_failed": True,
                "llm_error": str(exc), "raw_response": None}
    report = parse_self_report(parsed if isinstance(parsed, dict) else raw)
    return {
        "assessed_chance": report["predicted_closeness"],
        "assessed_bucket": report["predicted_bucket"],
        "llm_parse_failed": False,
        "llm_error": None,
        "raw_response": raw,
    }


class MockAssessor:
    def complete_json_prompt_with_raw(self, prompt: str) -> tuple[dict[str, Any], str]:
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        payload = {
            "predicted_bucket": ("top10", "top100", "top500", "beyond")[int(digest[0], 16) % 4],
            "predicted_closeness": (int(digest[1:4], 16) % 1000) / 1000.0,
        }
        return payload, json.dumps(payload)


CSV_COLUMNS = [
    "trace_file", "game_number", "proposer_model", "assessor_model", "child_id", "generation", "parent_rank",
    "operator", "proposed_words", "best_proposed_rank", "proposed_all_invalid", "outcome_rank",
    "stated_chance", "stated_bucket", "assessed_chance", "assessed_bucket", "llm_parse_failed", "prompt_sha256",
]


def _record(proposal: Proposal, assessor: str, prompt: str, call: dict[str, Any]) -> dict[str, Any]:
    return {
        "trace_file": proposal.trace_file,
        "game_number": proposal.game_number,
        "proposer_model": proposal.proposer_model,
        "assessor_model": assessor,
        "child_id": proposal.child_id,
        "event_index": proposal.event_index,
        "generation": proposal.generation,
        "parent_rank": proposal.parent_rank,
        "operator": proposal.operator,
        "proposed_words": list(proposal.proposed_words),
        "best_proposed_rank": proposal.best_proposed_rank,
        "proposed_all_invalid": proposal.proposed_all_invalid,
        "outcome_rank": proposal.outcome_rank,
        "stated_chance": proposal.stated_chance,
        "stated_bucket": proposal.stated_bucket,
        "reason": proposal.reason,
        "assessed_chance": call["assessed_chance"],
        "assessed_bucket": call["assessed_bucket"],
        "llm_parse_failed": call["llm_parse_failed"],
        "llm_error": call["llm_error"],
        "raw_response": call["raw_response"],
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt),
    }


def run_assessment(
    trace_paths: list[str],
    *,
    assessor: str,
    per_trace: int,
    seed: int,
    client_factory: Callable[[str], Any],
    existing_records: list[dict[str, Any]] | None = None,
    checkpoint: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = list(existing_records or [])
    done = {(r["trace_file"], r["child_id"]) for r in records}
    per_trace_meta: list[dict[str, Any]] = []
    client = None
    for path in trace_paths:
        trace_file = Path(path).name
        events = load_trace(path)
        eligible, skips = extract_proposals(events, trace_file)
        sampled = sample_stratified(eligible, per_trace, random.Random(f"{seed}:{trace_file}"))
        meta = {"trace_file": trace_file, "eligible": len(eligible), "sampled": len(sampled), "skipped": skips,
                "resumed": 0, "proposer_model": run_config(events).raw.get("llm_model")}
        per_trace_meta.append(meta)
        for proposal in sampled:
            if (trace_file, proposal.child_id) in done:
                meta["resumed"] += 1
                continue
            if client is None:
                client = client_factory(assessor)
            prompt = assessment_prompt(proposal)
            call = assess_call(client, prompt)
            records.append(_record(proposal, assessor, prompt, call))
        if checkpoint is not None:
            checkpoint(_assemble(records, per_trace_meta, assessor, per_trace, seed))
    return _assemble(records, per_trace_meta, assessor, per_trace, seed)


def _assemble(records, per_trace_meta, assessor, per_trace, seed) -> dict[str, Any]:
    return {
        "metadata": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "assessor_model": assessor,
            "per_trace": per_trace,
            "seed": seed,
            "assessment_request_sha256": hashlib.sha256(ASSESSMENT_REQUEST.encode("utf-8")).hexdigest()[:16],
            "traces": per_trace_meta,
            "total_sampled": sum(m["sampled"] for m in per_trace_meta),
            "total_records": len(records),
        },
        "records": records,
    }


def write_outputs(result: dict[str, Any], output_dir: str | Path) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "cross_assessment_records.json"
    tmp = json_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(json_path)
    csv_path = out / "cross_assessment_records.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in result["records"]:
            row = dict(record)
            row["proposed_words"] = ";".join(row.get("proposed_words") or [])
            writer.writerow(row)
    return json_path, csv_path


def _expand(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else ([pattern] if Path(pattern).exists() else []))
    return list(dict.fromkeys(paths))


def _real_client(model: str) -> Any:
    from contexto_solver.llm_client import LLMClient

    return LLMClient(provider="ollama", api_key="", model=model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-model assessment of stored proposals (calls Ollama).")
    parser.add_argument("traces", nargs="+", help="Raw trace path(s) or glob(s) of the proposer's runs.")
    parser.add_argument("--assessor", required=True, help="Ollama tag of the assessing model, e.g. qwen3:14b.")
    parser.add_argument("--per-trace", type=int, default=20, help="Proposals sampled per trace (default 20).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Deterministic mock assessor; no network.")
    parser.add_argument("--resume", action="store_true", help="Keep records already in --output.")
    args = parser.parse_args(argv)

    paths = _expand(args.traces)
    if not paths:
        raise SystemExit("No trace files matched.")
    existing: list[dict[str, Any]] = []
    previous = Path(args.output) / "cross_assessment_records.json"
    if args.resume and previous.exists() and previous.stat().st_size > 0:
        existing = json.loads(previous.read_text(encoding="utf-8")).get("records", [])
        print(f"Resuming: {len(existing)} records already in {previous}")

    result = run_assessment(
        paths,
        assessor=args.assessor,
        per_trace=args.per_trace,
        seed=args.seed,
        client_factory=(lambda model: MockAssessor()) if args.dry_run else _real_client,
        existing_records=existing,
        checkpoint=lambda partial: write_outputs(partial, args.output),
    )
    json_path, csv_path = write_outputs(result, args.output)
    meta = result["metadata"]
    print(f"Assessor {meta['assessor_model']}: traces {len(meta['traces'])}  sampled {meta['total_sampled']}  records {meta['total_records']}")
    for trace_meta in meta["traces"]:
        print(f"  - {trace_meta['trace_file']}: eligible={trace_meta['eligible']} sampled={trace_meta['sampled']} "
              f"skipped={trace_meta['skipped'] or '{}'} resumed={trace_meta['resumed']}")
    print(f"Wrote {json_path}\nWrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
