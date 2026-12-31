"""Who assesses better: the proposer in-completion, the same model asked again, another
model, a predictor fitted on the run's history, or the run's own hit rate so far? (offline)

Reads the ``cross_assessment_records.json`` files written by ``scripts/cross_assessment.py``
for every (proposer, assessor) pair, plus the proposer traces (for the history-based
predictor and the running hit rate), and compares every source of confidence on the
same proposals:

- ``original``: the stated chance written in the same completion as the proposal
  (what the paper graded);
- one row per assessor model (the proposer's own model is the post-hoc self-assessment);
- ``history_predictor``: logistic regression on the in-completion stated chance, the
  parent's rank, the generation, the operator and the number of proposed words, fitted
  on the proposer's other games (leave-one-game-out) over every eligible proposal;
- ``running_hit_rate``: the share of the run's earlier graded proposals that reached
  the top 100, the number the feedback block shows the operator.

For each source: mean confidence, hit rate, ECE, Brier, AUROC, Spearman rho against
the returned rank, each with a run-resampled 95% interval, and the paired Brier and
AUROC differences against ``original``. Only proposals rated by every assessor enter
the comparison, so every row is on the same proposals.

Usage (PowerShell):

    python scripts/cross_assessment_analysis.py "traces/cross_assessment/*/*/cross_assessment_records.json" `
        --traces "traces/batch/traces/rq1_A1/ea_llm_self_adaptive_api_*_run*_*.json" `
                 "traces/batch/traces/rq1_A4/ea_llm_self_adaptive_api_*_run*_*.json" `
                 "traces/batch/traces/rq1_A5/ea_llm_self_adaptive_api_*_run*_*.json" `
        --output traces/cross_assessment_analysis [--draws 2000] [--seed 0]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import stats

from contexto_solver.calibration_feedback import HIT_RANK
from contexto_solver.rq1.reader import ALL_INVALID_RANK, extract_individuals, load_trace, run_config

OPERATORS = ("s_mutation", "m_mutation", "ml_mutation", "l_mutation")


# --- metrics ---------------------------------------------------------------------------


def ece(scores: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float | None:
    if scores.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = idx == b
        if mask.any():
            total += (mask.sum() / scores.size) * abs(labels[mask].mean() - scores[mask].mean())
    return float(total)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    n_pos = int(labels.sum()); n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = stats.rankdata(scores)
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def spearman(scores: np.ndarray, ranks: np.ndarray) -> float | None:
    if scores.size < 3 or np.ptp(scores) == 0 or np.ptp(ranks) == 0:
        return None
    return float(stats.spearmanr(scores, ranks).statistic)


def _resampled(stat, rows: list[dict[str, Any]], draws: int, rng: np.random.Generator) -> dict[str, Any]:
    clusters: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        clusters.setdefault(row["trace_file"], []).append(row)
    keys = sorted(clusters)
    observed = stat(rows) if rows else None
    values: list[float] = []
    for _ in range(draws):
        picks = rng.integers(0, len(keys), size=len(keys))
        sample = [r for i in picks for r in clusters[keys[i]]]
        value = stat(sample)
        if value is not None:
            values.append(value)
    if not values:
        return {"observed": observed, "ci95_low": None, "ci95_high": None, "n_runs": len(keys)}
    return {"observed": observed, "ci95_low": float(np.percentile(values, 2.5)),
            "ci95_high": float(np.percentile(values, 97.5)), "n_runs": len(keys)}


# --- history predictor ------------------------------------------------------------------


def _features(stated: float, parent_rank: int | None, generation: Any, operator: str | None, n_words: int) -> list[float]:
    gen = float(generation) if isinstance(generation, (int, float)) else 0.0
    log_parent = math.log10(parent_rank + 1.0) if isinstance(parent_rank, int) and parent_rank > 0 else math.log10(1e4)
    ops = [1.0 if operator == name else 0.0 for name in OPERATORS]
    return [1.0, stated, log_parent, gen / 10.0, float(n_words)] + ops


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iterations: int = 50) -> np.ndarray:
    w = np.zeros(X.shape[1])
    reg = l2 * np.eye(X.shape[1]); reg[0, 0] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        grad = X.T @ (p - y) + reg @ w
        hess = (X * (p * (1 - p))[:, None]).T @ X + reg
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def _predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-X @ w))


def history_rows(trace_paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Every eligible proposal in the proposer traces, keyed by proposer model, in trace order."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for path in trace_paths:
        events = load_trace(path)
        config = run_config(events)
        model = config.raw.get("llm_model") or "unknown"
        hits_so_far = 0
        graded_so_far = 0
        for ind in extract_individuals(events, trace_file=Path(path).name):
            rank = ind.best_proposed_rank if ind.best_proposed_rank is not None else (ALL_INVALID_RANK if ind.proposed_all_invalid else None)
            if ind.predicted_closeness is None or rank is None:
                continue
            row = {
                "trace_file": Path(path).name,
                "game_number": config.game_number,
                "child_id": ind.child_id,
                "stated": float(ind.predicted_closeness),
                "hit": int(rank <= HIT_RANK),
                "rank": int(rank),
                "running_hit_rate": (hits_so_far / graded_so_far) if graded_so_far else None,
                "features": _features(float(ind.predicted_closeness), ind.parent_rank, ind.generation, ind.operator, len(ind.proposed_words)),
            }
            by_model.setdefault(model, []).append(row)
            graded_so_far += 1
            hits_so_far += row["hit"]
    return by_model


def leave_one_game_out(rows: list[dict[str, Any]]) -> dict[tuple[str, str | None], float]:
    """Predicted top-100 probability for every proposal, from a model fitted on the other games."""
    out: dict[tuple[str, str | None], float] = {}
    games = sorted({r["game_number"] for r in rows})
    for game in games:
        train = [r for r in rows if r["game_number"] != game]
        test = [r for r in rows if r["game_number"] == game]
        if len(train) < 50 or not test:
            continue
        X = np.asarray([r["features"] for r in train]); y = np.asarray([r["hit"] for r in train], dtype=float)
        w = _fit_logistic(X, y)
        preds = _predict(w, np.asarray([r["features"] for r in test]))
        for r, p in zip(test, preds):
            out[(r["trace_file"], r["child_id"])] = float(p)
    return out


# --- assembly ---------------------------------------------------------------------------


def load_records(patterns: list[str]) -> list[dict[str, Any]]:
    paths: list[str] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        paths.extend(matches if matches else ([pattern] if Path(pattern).exists() else []))
    records: list[dict[str, Any]] = []
    for path in dict.fromkeys(paths):
        records.extend(json.loads(Path(path).read_text(encoding="utf-8")).get("records", []))
    return records


def analyze(records: list[dict[str, Any]], history: dict[str, list[dict[str, Any]]], draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {"created_at": datetime.now().isoformat(timespec="seconds"), "draws": draws, "seed": seed, "proposers": {}}
    by_proposer: dict[str, dict[tuple[str, str | None], dict[str, Any]]] = {}
    assessors_by_proposer: dict[str, set[str]] = {}
    for rec in records:
        proposer = rec.get("proposer_model") or "unknown"
        key = (rec["trace_file"], rec.get("child_id"))
        entry = by_proposer.setdefault(proposer, {}).setdefault(key, {
            "trace_file": rec["trace_file"], "child_id": rec.get("child_id"), "game_number": rec.get("game_number"),
            "original": float(rec["stated_chance"]) if rec.get("stated_chance") is not None else None,
            "rank": rec.get("outcome_rank"), "assessed": {},
        })
        if rec.get("assessed_chance") is not None:
            entry["assessed"][rec["assessor_model"]] = float(rec["assessed_chance"])
        assessors_by_proposer.setdefault(proposer, set()).add(rec["assessor_model"])

    for proposer, entries in sorted(by_proposer.items()):
        assessors = sorted(assessors_by_proposer[proposer])
        hist = history.get(proposer, [])
        predicted = leave_one_game_out(hist) if hist else {}
        running = {(r["trace_file"], r["child_id"]): r["running_hit_rate"] for r in hist}
        rows = []
        for key, e in entries.items():
            if e["rank"] is None or e["original"] is None:
                continue
            if any(a not in e["assessed"] for a in assessors):
                continue
            row = {"trace_file": e["trace_file"], "child_id": e["child_id"], "game_number": e["game_number"],
                   "rank": int(e["rank"]), "hit": int(int(e["rank"]) <= HIT_RANK), "original": e["original"]}
            for a in assessors:
                row[a] = e["assessed"][a]
            if key in predicted:
                row["history_predictor"] = predicted[key]
            if running.get(key) is not None:
                row["running_hit_rate"] = running[key]
            rows.append(row)
        sources = ["original"] + assessors + (["history_predictor"] if any("history_predictor" in r for r in rows) else []) \
            + (["running_hit_rate"] if any("running_hit_rate" in r for r in rows) else [])

        def metric_rows(source):
            return [r for r in rows if source in r]

        def arr(sample, key):
            return np.asarray([r[key] for r in sample], dtype=float)

        table: dict[str, Any] = {}
        for source in sources:
            sub = metric_rows(source)
            if not sub:
                continue
            def mean_conf(s, source=source): return float(arr(s, source).mean()) if s else None
            def hit_rate(s): return float(arr(s, "hit").mean()) if s else None
            def ece_s(s, source=source): return ece(arr(s, source), arr(s, "hit")) if s else None
            def brier_s(s, source=source): return float(np.mean((arr(s, source) - arr(s, "hit")) ** 2)) if s else None
            def auroc_s(s, source=source): return auroc(arr(s, source), arr(s, "hit").astype(int)) if s else None
            def rho_s(s, source=source): return spearman(arr(s, source), arr(s, "rank")) if s else None
            def brier_diff(s, source=source):
                return float(np.mean((arr(s, source) - arr(s, "hit")) ** 2) - np.mean((arr(s, "original") - arr(s, "hit")) ** 2)) if s else None
            def auroc_diff(s, source=source):
                a = auroc(arr(s, source), arr(s, "hit").astype(int)); b = auroc(arr(s, "original"), arr(s, "hit").astype(int))
                return (a - b) if (a is not None and b is not None) else None
            table[source] = {
                "n": len(sub),
                "label": ("in-completion report" if source == "original" else
                          "post-hoc self-assessment" if source == proposer else
                          "history predictor (leave-one-game-out)" if source == "history_predictor" else
                          "running hit rate of the run" if source == "running_hit_rate" else f"assessed by {source}"),
                "mean_confidence": _resampled(mean_conf, sub, draws, rng),
                "hit_rate": hit_rate(sub),
                "ece": _resampled(ece_s, sub, draws, rng),
                "brier": _resampled(brier_s, sub, draws, rng),
                "auroc": _resampled(auroc_s, sub, draws, rng),
                "spearman": _resampled(rho_s, sub, draws, rng),
                "brier_minus_original": _resampled(brier_diff, sub, draws, rng) if source != "original" else None,
                "auroc_minus_original": _resampled(auroc_diff, sub, draws, rng) if source != "original" else None,
            }
        result["proposers"][proposer] = {"n_proposals": len(rows), "assessors": assessors, "sources": table, "_rows": rows}
    return result


def _flat(v): return v["observed"] if isinstance(v, dict) and "observed" in v else v


def write_outputs(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table_rows, paired_rows = [], []
    for proposer, block in result["proposers"].items():
        for source, m in block["sources"].items():
            row = {"proposer": proposer, "source": source, "label": m["label"], "n": m["n"], "hit_rate": m["hit_rate"]}
            for key in ("mean_confidence", "ece", "brier", "auroc", "spearman", "brier_minus_original", "auroc_minus_original"):
                v = m.get(key)
                row[key] = _flat(v)
                if isinstance(v, dict):
                    row[f"{key}_ci95_low"] = v["ci95_low"]; row[f"{key}_ci95_high"] = v["ci95_high"]
            table_rows.append(row)
        for r in block.pop("_rows"):
            paired_rows.append({"proposer": proposer, **r})
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, rows in (("table.csv", table_rows), ("paired.csv", paired_rows)):
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with (out_dir / name).open("w", newline="", encoding="utf-8") as h:
                w = csv.DictWriter(h, fieldnames=fields); w.writeheader(); w.writerows(rows)


def _print(result: dict[str, Any]) -> None:
    for proposer, block in result["proposers"].items():
        print(f"\nproposals by {proposer}: {block['n_proposals']} rated by every assessor")
        print(f"  {'source':40s} {'mean conf':>9s} {'hit':>5s} {'ECE':>6s} {'Brier':>6s} {'AUROC':>6s} {'rho':>6s} {'Brier-orig [95%]':>22s}")
        for source, m in block["sources"].items():
            d = m.get("brier_minus_original")
            diff = f"{d['observed']:+.3f} [{d['ci95_low']:+.3f}, {d['ci95_high']:+.3f}]" if d and d.get("observed") is not None else ""
            au = _flat(m["auroc"]); rho = _flat(m["spearman"])
            print(f"  {m['label']:40s} {_flat(m['mean_confidence']):>9.3f} {m['hit_rate']:>5.2f} {_flat(m['ece']):>6.3f} {_flat(m['brier']):>6.3f} "
                  f"{(au if au is not None else float('nan')):>6.3f} {(rho if rho is not None else float('nan')):>+6.2f} {diff:>22s}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare sources of confidence about stored proposals (offline).")
    parser.add_argument("records", nargs="+", help="cross_assessment_records.json path(s) or glob(s).")
    parser.add_argument("--traces", nargs="*", default=[], help="Proposer trace globs (for the history predictor and running hit rate).")
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    records = load_records(args.records)
    if not records:
        raise SystemExit("No records matched.")
    trace_paths: list[str] = []
    for pattern in args.traces:
        trace_paths.extend(sorted(glob.glob(pattern)))
    history = history_rows(trace_paths) if trace_paths else {}
    result = analyze(records, history, draws=args.draws, seed=args.seed)
    _print(result)
    write_outputs(result, Path(args.output))
    print(f"\nWrote {Path(args.output) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
