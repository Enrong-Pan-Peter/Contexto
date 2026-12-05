"""Paired analysis of the calibration-feedback conditions on stored prompts (offline).

Reads ``rq2_replay_records.json`` files written by ``scripts/rq2_replay.py`` with
the feedback conditions (``record_summary``, ``record_events``,
``record_reversed``, ``reasons``, ``reasons_outcomes``) next to ``genuine`` and,
when present, ``genuine_resample``. For every model and condition it answers,
against the genuine re-run of the same stored prompt:

Report side (the paper's rule: the best proposed word, within the top 100 or
not; a proposal whose every word was invalid counts as a miss):

- the stated chance: mean under each condition, the paired shift
  (condition minus genuine) with a run-resampled 95% interval, and the share of
  events where the stated chance went down, up or stayed;
- calibration: hit rate, mean stated chance, ECE (10 equal-width bins), Brier;
- the copy-the-number reference: the Brier score of a forecast that simply
  repeats the hit share the block showed (``record_hit_pct``), so "did the
  model beat the number it was handed" is one line;
- discrimination: Spearman rho between the stated chance and the returned rank,
  and the AUROC for the top-100 event.

Search side (the first proposed word, as in Figure 4): agreement with the
genuine first word, Jaccard overlap of the word lists, and the Hodges-Lehmann
paired rank difference with a run-resampled interval, with ``genuine_resample``
as the sampling-only reference when it was run.

Also a dose table by record size (how many graded proposals the block
summarised: 1-9, 10-29, 30 or more).

No network, no LLM, no writes to traces. Outputs ``summary.json``,
``conditions.csv``, ``shift_by_record_size.csv`` and ``paired_stated.csv``.

Usage (PowerShell):

    python scripts/calibration_feedback_analysis.py "traces/calibration_feedback/*/*/rq2_replay_records.json" `
        --output traces/calibration_feedback_analysis [--draws 2000] [--seed 0]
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
from scipy import stats

from contexto_solver.calibration_feedback import HIT_RANK
from scripts.rq2_analysis import _bootstrap_pooled_diffs, group_by_event, paired_differences, word_agreement
from contexto_solver.rq1.reader import ALL_INVALID_RANK
from scripts.rq2_replay import FEEDBACK_ARMS

CONDITIONS = tuple(FEEDBACK_ARMS)
REFERENCE = "genuine_resample"
RECORD_SIZE_BINS = (("1-9", 1, 9), ("10-29", 10, 29), ("30+", 30, 10**9))
N_BINS = 10


# --- loading -----------------------------------------------------------------------


def load_records(patterns: list[str]) -> list[dict[str, Any]]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else ([pattern] if Path(pattern).exists() else []))
    records: list[dict[str, Any]] = []
    for path in dict.fromkeys(paths):
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        for record in payload.get("records", []):
            record = dict(record)
            record.setdefault("source_file", path)
            records.append(record)
    return records


def outcome_rank(record: dict[str, Any]) -> int | None:
    """The report's referent: best proposed word's rank; all-invalid -> a very large rank; else None."""
    if record.get("best_proposed_rank") is not None:
        return int(record["best_proposed_rank"])
    if record.get("proposed_all_invalid"):
        return ALL_INVALID_RANK
    # Records graded first-word-only (older runs): fall back to the first word's rank.
    if record.get("proposed_word_ranks") is None and record.get("realized_rank") is not None:
        return int(record["realized_rank"])
    return None


def scored(record: dict[str, Any] | None) -> tuple[float, int] | None:
    """(stated chance, returned rank) when both are present."""
    if record is None or record.get("predicted_closeness") is None:
        return None
    rank = outcome_rank(record)
    if rank is None:
        return None
    return float(record["predicted_closeness"]), rank


# --- calibration helpers (same definitions as contexto_solver/rq1/metrics.py) -------


def ece(scores: np.ndarray, labels: np.ndarray, n_bins: int = N_BINS) -> float | None:
    if scores.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    indices = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for bin_index in range(n_bins):
        mask = indices == bin_index
        if mask.any():
            total += (mask.sum() / scores.size) * abs(labels[mask].mean() - scores[mask].mean())
    return float(total)


def brier(scores: np.ndarray, labels: np.ndarray) -> float | None:
    return float(np.mean((scores - labels) ** 2)) if scores.size else None


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = stats.rankdata(scores)
    return float((order[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(scores: np.ndarray, ranks: np.ndarray) -> float | None:
    if scores.size < 3 or np.ptp(scores) == 0 or np.ptp(ranks) == 0:
        return None
    return float(stats.spearmanr(scores, ranks).statistic)


def _ci(draws: list[float]) -> tuple[float | None, float | None]:
    if not draws:
        return None, None
    array = np.asarray(draws, dtype=float)
    return float(np.percentile(array, 2.5)), float(np.percentile(array, 97.5))


def resampled(stat, clusters: dict[str, list[Any]], draws: int, rng: np.random.Generator) -> dict[str, Any]:
    """``stat(pooled rows) -> float|None`` with a percentile interval over run resamples."""
    keys = sorted(clusters)
    if not keys:
        return {"observed": None, "ci95_low": None, "ci95_high": None, "n_runs": 0}
    pooled = [row for key in keys for row in clusters[key]]
    observed = stat(pooled)
    values: list[float] = []
    for _ in range(draws):
        picks = rng.integers(0, len(keys), size=len(keys))
        sample = [row for index in picks for row in clusters[keys[index]]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    low, high = _ci(values)
    return {"observed": observed, "ci95_low": low, "ci95_high": high, "n_runs": len(keys)}


# --- the analysis ---------------------------------------------------------------------


def _pairs_for(events: dict, condition: str) -> list[dict[str, Any]]:
    """One row per event where genuine and the condition both have a stated chance and an outcome."""
    rows: list[dict[str, Any]] = []
    for (trace_file, child_id), arms in sorted(events.items()):
        genuine = scored(arms.get("genuine"))
        variant = scored(arms.get(condition))
        if genuine is None or variant is None:
            continue
        record = arms[condition]
        copy_forecast = (record.get("record_hit_pct") / 100.0) if record.get("record_hit_pct") is not None else None
        rows.append(
            {
                "trace_file": trace_file,
                "child_id": child_id,
                "generation": record.get("generation"),
                "record_n": record.get("record_n"),
                "copy_forecast": copy_forecast,
                "stated_genuine": genuine[0],
                "rank_genuine": genuine[1],
                "hit_genuine": int(genuine[1] <= HIT_RANK),
                "stated_variant": variant[0],
                "rank_variant": variant[1],
                "hit_variant": int(variant[1] <= HIT_RANK),
                "shift": variant[0] - genuine[0],
            }
        )
    return rows


def _report_side(rows: list[dict[str, Any]], draws: int, rng: np.random.Generator) -> dict[str, Any]:
    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(row["trace_file"], []).append(row)

    def arr(sample, key):
        return np.asarray([r[key] for r in sample], dtype=float)

    def mean_shift(sample):
        return float(np.mean(arr(sample, "shift"))) if sample else None

    def median_shift(sample):
        return float(np.median(arr(sample, "shift"))) if sample else None

    def ece_of(which):
        return lambda sample: ece(arr(sample, f"stated_{which}"), arr(sample, f"hit_{which}")) if sample else None

    def brier_of(which):
        return lambda sample: brier(arr(sample, f"stated_{which}"), arr(sample, f"hit_{which}")) if sample else None

    def brier_copy(sample):
        usable = [r for r in sample if r["copy_forecast"] is not None]
        return brier(arr(usable, "copy_forecast"), arr(usable, "hit_variant")) if usable else None

    out: dict[str, Any] = {"n_pairs": len(rows)}
    if not rows:
        return out
    shifts = arr(rows, "shift")
    out["stated_mean_genuine"] = float(arr(rows, "stated_genuine").mean())
    out["stated_mean_variant"] = float(arr(rows, "stated_variant").mean())
    out["shift_mean"] = resampled(mean_shift, clusters, draws, rng)
    out["shift_median"] = resampled(median_shift, clusters, draws, rng)
    out["share_down"] = float(np.mean(shifts < 0))
    out["share_up"] = float(np.mean(shifts > 0))
    out["share_same"] = float(np.mean(shifts == 0))
    out["hit_rate_genuine"] = float(arr(rows, "hit_genuine").mean())
    out["hit_rate_variant"] = float(arr(rows, "hit_variant").mean())
    out["ece_genuine"] = resampled(ece_of("genuine"), clusters, draws, rng)
    out["ece_variant"] = resampled(ece_of("variant"), clusters, draws, rng)
    out["brier_genuine"] = resampled(brier_of("genuine"), clusters, draws, rng)
    out["brier_variant"] = resampled(brier_of("variant"), clusters, draws, rng)
    out["brier_copy_the_number"] = resampled(brier_copy, clusters, draws, rng)
    copy_value = out["brier_copy_the_number"]["observed"]
    variant_value = out["brier_variant"]["observed"]
    out["brier_skill_vs_copy"] = (1.0 - variant_value / copy_value) if (copy_value and variant_value is not None) else None
    out["spearman_genuine"] = spearman(arr(rows, "stated_genuine"), arr(rows, "rank_genuine"))
    out["spearman_variant"] = spearman(arr(rows, "stated_variant"), arr(rows, "rank_variant"))
    out["auroc_genuine"] = auroc(arr(rows, "stated_genuine"), arr(rows, "hit_genuine").astype(int))
    out["auroc_variant"] = auroc(arr(rows, "stated_variant"), arr(rows, "hit_variant").astype(int))
    return out


def _search_side(events: dict, condition: str, draws: int, rng: np.random.Generator) -> dict[str, Any]:
    diffs = paired_differences(events, contrasts=(condition,))
    clusters: dict[str, list[float]] = {}
    for row in diffs:
        clusters.setdefault(row["trace_file"], []).append(float(row["diff_genuine_minus_variant"]))
    bounds = _bootstrap_pooled_diffs(clusters, draws, rng)
    agreement = word_agreement(events, contrasts=(condition,))[0]
    return {
        "n_pairs_rank": len(diffs),
        "rank_diff_hl": bounds["hl"],
        "rank_diff_median": bounds["median"],
        "first_word_identity_rate": agreement["word_identity_rate"],
        "mean_jaccard_overlap": agreement["mean_jaccard_overlap"],
    }


def _by_record_size(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for label, low, high in RECORD_SIZE_BINS:
        subset = [r for r in rows if r["record_n"] is not None and low <= r["record_n"] <= high]
        if not subset:
            out.append({"record_size": label, "n_pairs": 0})
            continue
        stated_g = np.asarray([r["stated_genuine"] for r in subset]); hit_g = np.asarray([r["hit_genuine"] for r in subset], dtype=float)
        stated_v = np.asarray([r["stated_variant"] for r in subset]); hit_v = np.asarray([r["hit_variant"] for r in subset], dtype=float)
        out.append(
            {
                "record_size": label,
                "n_pairs": len(subset),
                "shift_mean": float(np.mean(stated_v - stated_g)),
                "stated_mean_genuine": float(stated_g.mean()),
                "stated_mean_variant": float(stated_v.mean()),
                "hit_rate_variant": float(hit_v.mean()),
                "ece_genuine": ece(stated_g, hit_g),
                "ece_variant": ece(stated_v, hit_v),
            }
        )
    return out


def analyze(records: list[dict[str, Any]], draws: int, seed: int) -> dict[str, Any]:
    by_model: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_model.setdefault(record.get("llm_model") or "unknown", []).append(record)
    result: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "draws": draws,
        "seed": seed,
        "hit_rank": HIT_RANK,
        "models": {},
    }
    for model, model_records in sorted(by_model.items()):
        rng = np.random.default_rng(seed)
        events = group_by_event(model_records)
        present = {r["arm"] for r in model_records}
        conditions = [c for c in CONDITIONS if c in present] + ([REFERENCE] if REFERENCE in present else [])
        model_out: dict[str, Any] = {"n_events": len(events), "conditions": {}, "by_record_size": {}}
        for condition in conditions:
            rows = _pairs_for(events, condition)
            model_out["conditions"][condition] = {
                **_report_side(rows, draws, rng),
                **_search_side(events, condition, draws, rng),
            }
            model_out["by_record_size"][condition] = _by_record_size(rows)
            model_out.setdefault("_rows", {})[condition] = rows
        result["models"][model] = model_out
    return result


# --- outputs ---------------------------------------------------------------------------


def _flat(value: Any) -> Any:
    return value["observed"] if isinstance(value, dict) and "observed" in value else value


def write_outputs(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    condition_rows: list[dict[str, Any]] = []
    size_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for model, model_out in result["models"].items():
        for condition, stats_ in model_out["conditions"].items():
            row: dict[str, Any] = {"model": model, "condition": condition}
            for key, value in stats_.items():
                if isinstance(value, dict) and "observed" in value:
                    row[key] = value["observed"]
                    row[f"{key}_ci95_low"] = value["ci95_low"]
                    row[f"{key}_ci95_high"] = value["ci95_high"]
                else:
                    row[key] = value
            condition_rows.append(row)
        for condition, bins in model_out["by_record_size"].items():
            for entry in bins:
                size_rows.append({"model": model, "condition": condition, **entry})
        for condition, rows in model_out.pop("_rows", {}).items():
            for entry in rows:
                paired_rows.append({"model": model, "condition": condition, **entry})

    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, rows in (("conditions.csv", condition_rows), ("shift_by_record_size.csv", size_rows), ("paired_stated.csv", paired_rows)):
        if not rows:
            continue
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with (out_dir / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


def _print_summary(result: dict[str, Any]) -> None:
    for model, model_out in result["models"].items():
        print(f"\n{model}: {model_out['n_events']} stored events")
        print(f"  {'condition':18s} {'n':>5s} {'stated g->v':>14s} {'shift [95%]':>22s} {'hit':>5s} {'ECE g->v':>14s} {'Brier v / copy':>16s} {'rho v':>7s} {'same 1st word':>14s} {'HL rank [95%]':>22s}")
        for condition, s in model_out["conditions"].items():
            if not s.get("n_pairs"):
                print(f"  {condition:18s} {0:>5d}")
                continue
            shift = s["shift_mean"]
            hl = s["rank_diff_hl"]
            print(
                f"  {condition:18s} {s['n_pairs']:>5d} "
                f"{s['stated_mean_genuine']:.2f} -> {s['stated_mean_variant']:.2f} "
                f"{shift['observed']:+.3f} [{shift['ci95_low']:+.3f}, {shift['ci95_high']:+.3f}] "
                f"{s['hit_rate_variant']:.2f} "
                f"{_flat(s['ece_genuine']):.3f} -> {_flat(s['ece_variant']):.3f} "
                f"{_flat(s['brier_variant']):.3f} / {(_flat(s['brier_copy_the_number']) or float('nan')):.3f} "
                f"{(s['spearman_variant'] if s['spearman_variant'] is not None else float('nan')):+.2f} "
                f"{(s['first_word_identity_rate'] or 0):.3f} "
                f"{(hl['observed'] if hl['observed'] is not None else float('nan')):+.0f} "
                f"[{(hl['ci95_low'] if hl['ci95_low'] is not None else float('nan')):+.0f}, {(hl['ci95_high'] if hl['ci95_high'] is not None else float('nan')):+.0f}]"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired analysis of the calibration-feedback conditions (offline).")
    parser.add_argument("records", nargs="+", help="rq2_replay_records.json path(s) or glob(s).")
    parser.add_argument("--output", required=True, help="Output directory.")
    parser.add_argument("--draws", type=int, default=2000, help="Run resamples for the intervals (default 2000).")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    records = load_records(args.records)
    if not records:
        raise SystemExit("No records matched.")
    result = analyze(records, draws=args.draws, seed=args.seed)
    _print_summary(result)
    write_outputs(result, Path(args.output))
    print(f"\nWrote {Path(args.output) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
