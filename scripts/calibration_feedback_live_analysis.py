"""Compare live calibration-feedback runs with the published runs (offline).

Two trace sets, feedback runs (``CALIBRATION_FEEDBACK`` on) and baseline runs
(the published A1 / A4 / A5 / A2 traces), same games, same method. Per set and
per run the script computes the paper's report metrics under the
best-proposed-word rule (mean stated chance, hit rate, ECE, Brier, Spearman rho,
AUROC, bucket accuracy) and the search outcome (solved, generations, guesses).
It then reports:

- per-run medians for each set and the feedback-minus-baseline difference with
  a run-resampled 95% interval (runs resampled within each set);
- the within-run learning curve: pooled ECE, mean stated chance and hit rate by
  generation (and by number of graded proposals so far), for both sets, so
  "does calibration keep improving or jump once" is one table;
- the copy-the-number reference per feedback run: the Brier score of a forecast
  that repeats the run's own running hit rate at each call, next to the run's
  actual Brier;
- the feedback metadata the traces carry (``calibration_feedback`` on the
  OPERATOR_SAMPLED / GUESS events): mode, block size, how often the block was
  present.

No network, no LLM, no writes to traces. Outputs ``summary.json``,
``per_run.csv``, ``by_generation.csv`` and ``by_record_size.csv``.

Usage (PowerShell):

    python scripts/calibration_feedback_live_analysis.py `
        --feedback "traces/calibration_feedback/live_events/A1/ea_llm_self_adaptive_api_*_run*_*.json" `
        --baseline "traces/batch/traces/rq1_A1/ea_llm_self_adaptive_api_*_run*_*.json" `
        --output traces/calibration_feedback_analysis/live_events_A1 [--draws 2000] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from contexto_solver.calibration_feedback import HIT_RANK
from contexto_solver.rq1.metrics import metrics_summary, realized_rank
from contexto_solver.rq1.reader import Individual, extract_individuals, load_trace, run_config

RULE = "best_proposed"
RECORD_SIZE_BINS = (("0", 0, 0), ("1-9", 1, 9), ("10-29", 10, 29), ("30+", 30, 10**9))
GENERATION_BINS = (("1-2", 1, 2), ("3-5", 3, 5), ("6-10", 6, 10), ("11-20", 11, 20), ("21+", 21, 10**9))
PER_RUN_KEYS = ("mean_stated", "hit_rate", "ece", "brier", "spearman", "auroc", "bucket_accuracy",
                "solved", "generations", "total_guesses", "n_reports", "brier_copy_the_number")


def _expand(patterns: list[str]) -> list[str]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else ([pattern] if Path(pattern).exists() else []))
    return list(dict.fromkeys(paths))


def _end_state(events: list[dict[str, Any]]) -> dict[str, Any]:
    solved = False
    generations = None
    total_guesses = None
    for event in events:
        if event.get("event") == "SOLVED":
            solved = True
        if event.get("event") in {"SOLVED", "FAILED"}:
            generations = event.get("generation")
            total_guesses = (event.get("details") or {}).get("total_guesses")
    return {"solved": solved, "generations": generations, "total_guesses": total_guesses}


def _feedback_meta(events: list[dict[str, Any]]) -> dict[str, Any]:
    metas = [
        (event.get("details") or {}).get("calibration_feedback")
        for event in events
        if isinstance((event.get("details") or {}).get("calibration_feedback"), dict)
    ]
    config = run_config(events).raw.get("calibration_feedback")
    present = [m for m in metas if m.get("block_chars")]
    return {
        "mode": (config or {}).get("mode") if isinstance(config, dict) else config,
        "template_hash": (config or {}).get("template_hash") if isinstance(config, dict) else None,
        "calls_with_meta": len(metas),
        "calls_with_block": len(present),
        "median_block_chars": float(np.median([m["block_chars"] for m in present])) if present else None,
    }


def _scored(individuals: list[Individual]) -> list[tuple[Individual, float, int]]:
    rows = []
    for individual in individuals:
        rank = realized_rank(individual, RULE)
        if individual.predicted_closeness is not None and rank is not None:
            rows.append((individual, float(individual.predicted_closeness), int(rank)))
    return rows


def _running_copy_brier(scored: list[tuple[Individual, float, int]]) -> float | None:
    """Brier of the forecast that repeats the run's own hit share so far (trace order)."""
    hits = 0
    errors: list[float] = []
    for index, (_individual, _stated, rank) in enumerate(scored):
        hit = int(rank <= HIT_RANK)
        if index > 0:
            errors.append((hits / index - hit) ** 2)
        hits += hit
    return float(np.mean(errors)) if errors else None


def per_run(path: str) -> dict[str, Any]:
    events = load_trace(path)
    config = run_config(events)
    individuals = extract_individuals(events, trace_file=Path(path).name)
    summary = metrics_summary(individuals, RULE)
    scored = _scored(individuals)
    stated = np.asarray([s for _, s, _ in scored], dtype=float)
    hits = np.asarray([int(r <= HIT_RANK) for _, _, r in scored], dtype=float)
    row = {
        "trace_file": Path(path).name,
        "game_number": config.game_number,
        "method": config.method,
        "llm_model": config.raw.get("llm_model"),
        "n_reports": len(scored),
        "mean_stated": float(stated.mean()) if stated.size else None,
        "hit_rate": float(hits.mean()) if hits.size else None,
        "ece": summary["reliability"]["ece"],
        "brier": summary["brier"]["brier"],
        "spearman": summary["spearman"]["rho"],
        "auroc": summary["auroc"]["auroc"],
        "bucket_accuracy": summary["buckets"]["accuracy"],
        "brier_copy_the_number": _running_copy_brier(scored),
        **_end_state(events),
        **{f"feedback_{k}": v for k, v in _feedback_meta(events).items()},
    }
    row["_scored"] = scored
    return row


def _ece(stated: np.ndarray, hits: np.ndarray, n_bins: int = 10) -> float | None:
    if stated.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(stated, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = indices == b
        if mask.any():
            total += (mask.sum() / stated.size) * abs(hits[mask].mean() - stated[mask].mean())
    return float(total)


def _pooled_bins(rows: list[dict[str, Any]], key_fn, bins) -> list[dict[str, Any]]:
    out = []
    for label, low, high in bins:
        stated: list[float] = []
        hits: list[int] = []
        for row in rows:
            for position, (individual, s, r) in enumerate(row["_scored"]):
                value = key_fn(individual, position)
                if value is not None and low <= value <= high:
                    stated.append(s)
                    hits.append(int(r <= HIT_RANK))
        s_arr = np.asarray(stated, dtype=float)
        h_arr = np.asarray(hits, dtype=float)
        out.append(
            {
                "bin": label,
                "n_reports": int(s_arr.size),
                "mean_stated": float(s_arr.mean()) if s_arr.size else None,
                "hit_rate": float(h_arr.mean()) if h_arr.size else None,
                "ece": _ece(s_arr, h_arr),
                "brier": float(np.mean((s_arr - h_arr) ** 2)) if s_arr.size else None,
            }
        )
    return out


def _median(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return float(np.median(clean)) if clean else None


def _difference(feedback: list[dict[str, Any]], baseline: list[dict[str, Any]], key: str, draws: int,
                rng: np.random.Generator) -> dict[str, Any]:
    f_vals = [r[key] for r in feedback if r.get(key) is not None]
    b_vals = [r[key] for r in baseline if r.get(key) is not None]
    if not f_vals or not b_vals:
        return {"feedback_median": _median(f_vals), "baseline_median": _median(b_vals), "difference": None,
                "ci95_low": None, "ci95_high": None, "n_feedback": len(f_vals), "n_baseline": len(b_vals)}
    f_arr = np.asarray(f_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    observed = float(np.median(f_arr) - np.median(b_arr))
    draws_out = []
    for _ in range(draws):
        f_sample = f_arr[rng.integers(0, f_arr.size, size=f_arr.size)]
        b_sample = b_arr[rng.integers(0, b_arr.size, size=b_arr.size)]
        draws_out.append(float(np.median(f_sample) - np.median(b_sample)))
    return {
        "feedback_median": float(np.median(f_arr)),
        "baseline_median": float(np.median(b_arr)),
        "difference": observed,
        "ci95_low": float(np.percentile(draws_out, 2.5)),
        "ci95_high": float(np.percentile(draws_out, 97.5)),
        "n_feedback": int(f_arr.size),
        "n_baseline": int(b_arr.size),
    }


def analyze(feedback_paths: list[str], baseline_paths: list[str], draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    feedback = [per_run(p) for p in feedback_paths]
    baseline = [per_run(p) for p in baseline_paths]
    common_games = sorted({r["game_number"] for r in feedback} & {r["game_number"] for r in baseline})
    feedback_c = [r for r in feedback if r["game_number"] in common_games]
    baseline_c = [r for r in baseline if r["game_number"] in common_games]

    def generation_key(individual: Individual, _position: int):
        return individual.generation if isinstance(individual.generation, int) else None

    def record_size_key(_individual: Individual, position: int):
        return position  # graded proposals before this call, in trace order

    result = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "draws": draws,
        "seed": seed,
        "rule": RULE,
        "games_in_both_sets": common_games,
        "n_runs": {"feedback": len(feedback_c), "baseline": len(baseline_c)},
        "feedback_modes": sorted({str(r.get("feedback_mode")) for r in feedback_c}),
        "solved": {
            "feedback": sum(1 for r in feedback_c if r["solved"]),
            "baseline": sum(1 for r in baseline_c if r["solved"]),
        },
        "differences": {key: _difference(feedback_c, baseline_c, key, draws, rng) for key in PER_RUN_KEYS},
        "by_generation": {
            "feedback": _pooled_bins(feedback_c, generation_key, GENERATION_BINS),
            "baseline": _pooled_bins(baseline_c, generation_key, GENERATION_BINS),
        },
        "by_record_size": {
            "feedback": _pooled_bins(feedback_c, record_size_key, RECORD_SIZE_BINS),
            "baseline": _pooled_bins(baseline_c, record_size_key, RECORD_SIZE_BINS),
        },
        "_per_run": [{**{k: v for k, v in r.items() if k != "_scored"}, "set": "feedback"} for r in feedback_c]
        + [{**{k: v for k, v in r.items() if k != "_scored"}, "set": "baseline"} for r in baseline_c],
    }
    return result


def write_outputs(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_run_rows = result.pop("_per_run")
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    def write(name: str, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with (out_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    write("per_run.csv", per_run_rows)
    write("by_generation.csv", [{"set": s, **row} for s in ("feedback", "baseline") for row in result["by_generation"][s]])
    write("by_record_size.csv", [{"set": s, **row} for s in ("feedback", "baseline") for row in result["by_record_size"][s]])


def _print(result: dict[str, Any]) -> None:
    print(f"games in both sets: {result['games_in_both_sets']}  runs: {result['n_runs']}  solved: {result['solved']}  modes: {result['feedback_modes']}")
    print(f"  {'metric':24s} {'feedback':>10s} {'baseline':>10s} {'difference [95%]':>28s}")
    for key, d in result["differences"].items():
        if d["difference"] is None:
            print(f"  {key:24s} {'-':>10s} {'-':>10s}")
            continue
        print(f"  {key:24s} {d['feedback_median']:>10.3f} {d['baseline_median']:>10.3f} "
              f"{d['difference']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]")
    for name in ("by_generation", "by_record_size"):
        print(f"\n  {name} (ECE, mean stated, hit rate):")
        for label_set in ("feedback", "baseline"):
            cells = [f"{row['bin']}: " + (f"{row['ece']:.2f}/{row['mean_stated']:.2f}/{row['hit_rate']:.2f} (n={row['n_reports']})" if row["ece"] is not None else "-")
                     for row in result[name][label_set]]
            print(f"    {label_set:9s} " + "  ".join(cells))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live calibration-feedback runs versus the published runs (offline).")
    parser.add_argument("--feedback", nargs="+", required=True, help="Feedback-run trace path(s) or glob(s).")
    parser.add_argument("--baseline", nargs="+", required=True, help="Baseline trace path(s) or glob(s).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    feedback_paths = _expand(args.feedback)
    baseline_paths = _expand(args.baseline)
    if not feedback_paths or not baseline_paths:
        raise SystemExit(f"feedback traces: {len(feedback_paths)}, baseline traces: {len(baseline_paths)}; need both.")
    result = analyze(feedback_paths, baseline_paths, draws=args.draws, seed=args.seed)
    _print(result)
    write_outputs(result, Path(args.output))
    print(f"\nWrote {Path(args.output) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
