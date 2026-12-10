"""Completeness check for the calibration-feedback jobs (offline, read-only).

Walks ``traces/calibration_feedback/`` and says, per job output, whether it holds
what the analysis scripts need:

Stored prompts (``stored/<arm>/<game>/rq2_replay_records.json``): the number of
stored calls sampled, the records per condition against that number (a feedback
condition may legitimately have fewer: calls with nothing graded before them are
skipped), parse failures, invalid first words, and missing games.

Live runs (``live_<mode>/<arm>/<arm>_<method>_game<game>.json`` plus the raw
traces they list): runs per game against the five expected, solved counts, the
feedback mode each trace's RUN_CONFIG carries, how many calls actually carried
a block, self-report parse rates, and missing games or traces.

Prints a table per job type and a one-line verdict; exit code 1 when something
is incomplete. Usage (cluster or PowerShell, repository root):

    python scripts/calibration_feedback_check.py [--root traces/calibration_feedback]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contexto_solver.rq1.reader import extract_individuals, load_trace, run_config
from scripts.rq2_replay import FEEDBACK_ARMS

EA_GAMES = (1303, 1307, 1319, 1327, 1335, 1352, 1364, 1365, 1372, 1384)
DIRECT_GAMES = (1303, 1307, 1319, 1335, 1372)
RUNS_PER_GAME = 5


def check_stored(root: Path) -> bool:
    base = root / "stored"
    if not base.exists():
        print("stored prompts: no folder", base)
        return False
    ok = True
    print("\nSTORED PROMPTS")
    print(f"  {'arm':4s} {'game':5s} {'calls':>5s} {'no-rec':>6s}  records per condition (expected = calls, feedback conditions = calls minus no-record calls)")
    for arm_dir in sorted(base.iterdir()):
        if not arm_dir.is_dir():
            continue
        games_seen: set[int] = set()
        for game_dir in sorted(arm_dir.iterdir()):
            path = game_dir / "rq2_replay_records.json"
            if not path.exists():
                print(f"  {arm_dir.name:4s} {game_dir.name:5s}  MISSING {path.name}")
                ok = False
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            meta = payload.get("metadata", {})
            records = payload.get("records", [])
            calls = int(meta.get("total_events", 0))
            arms = list(meta.get("arms", []))
            feedback_requested = [a for a in arms if a in FEEDBACK_ARMS]
            no_record_pairs = sum(int(t.get("skipped_no_record", 0)) for t in meta.get("traces", []))
            no_record_calls = (no_record_pairs // len(feedback_requested)) if feedback_requested else 0
            counts = Counter(r["arm"] for r in records)
            parse_failed = sum(1 for r in records if r.get("llm_parse_failed"))
            no_stated = sum(1 for r in records if r.get("predicted_closeness") is None)
            invalid_first = sum(1 for r in records if r.get("proposed_word_invalid"))
            cells = []
            complete = True
            for arm in arms:
                expected = calls - (no_record_calls if arm in FEEDBACK_ARMS else 0)
                got = counts.get(arm, 0)
                flag = "" if got >= expected else "!"
                complete &= got >= expected
                cells.append(f"{arm}={got}{flag}")
            try:
                games_seen.add(int(game_dir.name))
            except ValueError:
                pass
            status = "complete" if complete and calls else "INCOMPLETE"
            print(f"  {arm_dir.name:4s} {game_dir.name:5s} {calls:>5d} {no_record_calls:>6d}  {' '.join(cells)}  "
                  f"[parse failed {parse_failed}, no stated chance {no_stated}, invalid first word {invalid_first}]  {status}")
            ok &= complete and calls > 0
        missing = sorted(set(EA_GAMES) - games_seen)
        if missing:
            print(f"  {arm_dir.name:4s} missing games: {missing}")
            ok = False
    return ok


def _trace_facts(path: Path) -> dict[str, Any]:
    events = load_trace(path)
    config = run_config(events)
    feedback = config.raw.get("calibration_feedback")
    mode = feedback.get("mode") if isinstance(feedback, dict) else feedback
    metas = [
        (e.get("details") or {}).get("calibration_feedback")
        for e in events
        if isinstance((e.get("details") or {}).get("calibration_feedback"), dict)
    ]
    individuals = extract_individuals(events, trace_file=path.name)
    with_block = sum(1 for m in metas if m.get("block_chars"))
    parsed = sum(1 for i in individuals if i.predicted_closeness is not None)
    solved = any(e.get("event") == "SOLVED" for e in events)
    return {
        "mode": mode,
        "calls": len(metas),
        "with_block": with_block,
        "reports": len(individuals),
        "parsed": parsed,
        "solved": solved,
        "model": config.raw.get("llm_model"),
    }


def check_live(root: Path) -> bool:
    folders = sorted(p for p in root.glob("live_*") if p.is_dir())
    if not folders:
        print("\nlive runs: no live_<mode> folders under", root)
        return False
    ok = True
    for mode_dir in folders:
        expected_mode = mode_dir.name[len("live_"):]
        print(f"\nLIVE RUNS  {mode_dir.name}")
        print(f"  {'arm':4s} {'game':5s} {'runs':>4s} {'solved':>6s} {'mode in RUN_CONFIG':>18s} {'calls':>6s} {'with block':>10s} {'reports':>8s} {'parsed':>7s}")
        for arm_dir in sorted(p for p in mode_dir.iterdir() if p.is_dir()):
            games_expected = DIRECT_GAMES if arm_dir.name == "A2" else EA_GAMES
            games_seen: set[int] = set()
            for summary in sorted(arm_dir.glob(f"{arm_dir.name}_*_game*.json")):
                payload = json.loads(summary.read_text(encoding="utf-8"))
                runs = payload.get("runs", [])
                game = payload.get("metadata", {}).get("game_numbers", [None])[0]
                try:
                    games_seen.add(int(game))
                except (TypeError, ValueError):
                    pass
                facts = []
                missing_traces = 0
                for run in runs:
                    trace = run.get("trace_path")
                    candidates = [Path(trace)] if trace else []
                    if trace:
                        candidates.append(arm_dir / Path(trace).name)
                    found = next((c for c in candidates if c.exists()), None)
                    if found is None:
                        missing_traces += 1
                        continue
                    facts.append(_trace_facts(found))
                modes = sorted({str(f["mode"]) for f in facts})
                solved = sum(1 for f in facts if f["solved"])
                calls = sum(f["calls"] for f in facts)
                with_block = sum(f["with_block"] for f in facts)
                reports = sum(f["reports"] for f in facts)
                parsed = sum(f["parsed"] for f in facts)
                problems = []
                if len(runs) < RUNS_PER_GAME:
                    problems.append(f"only {len(runs)} of {RUNS_PER_GAME} runs")
                if missing_traces:
                    problems.append(f"{missing_traces} trace file(s) missing")
                if any(m != expected_mode for m in modes):
                    problems.append(f"mode {modes} != {expected_mode}")
                if calls and with_block == 0:
                    problems.append("no call carried a block")
                errors = [r.get("error") for r in runs if r.get("error")]
                if errors:
                    problems.append(f"{len(errors)} run(s) with error")
                status = "complete" if not problems else "INCOMPLETE: " + "; ".join(problems)
                ok &= not problems
                print(f"  {arm_dir.name:4s} {str(game):5s} {len(runs):>4d} {solved:>6d} {','.join(modes) or '-':>18s} {calls:>6d} {with_block:>10d} {reports:>8d} {parsed:>7d}  {status}")
            missing = sorted(set(games_expected) - games_seen)
            if missing:
                print(f"  {arm_dir.name:4s} missing games: {missing}")
                ok = False
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Completeness check for the calibration-feedback job outputs.")
    parser.add_argument("--root", default="traces/calibration_feedback")
    parser.add_argument("--skip-stored", action="store_true")
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root)
    stored_ok = True if args.skip_stored else check_stored(root)
    live_ok = True if args.skip_live else check_live(root)
    print()
    print("stored prompts:", "complete" if stored_ok else "incomplete (see lines marked ! or INCOMPLETE)")
    print("live runs:     ", "complete" if live_ok else "incomplete (see INCOMPLETE lines)")
    return 0 if (stored_ok and live_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
