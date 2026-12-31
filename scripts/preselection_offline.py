"""Pre-selection from stored runs: if only some of a generation's children had been
evaluated, chosen by a confidence score, would the generation's best child have survived?

Evolutionary pre-selection (Emmerich et al. 2002, Ulmer et al. 2003, Jin 2005) produces
more offspring than the budget allows and evaluates only those an estimate of fitness
ranks highest. This script asks, from the published Contexto runs and without new
searches, how good four such estimates would have been at that job:

- ``self_report``: the operator's own stated chance for the child (ties broken at random);
- ``history_predictor``: logistic regression on the stated chance, the parent's rank, the
  generation, the operator and the number of proposed words, fitted on the same model's
  other games (leave-one-game-out), the Q2 predictor;
- ``random``: children kept at random (the control);
- ``perfect``: the true rank of the child's best proposed word (the upper bound).

For every generation with at least two graded children and every number ``k`` of children
kept (1 to n-1), each rule keeps the ``k`` highest-scoring children. Three outcomes per
generation: whether the child with the best true rank was kept (``retained_best``), how
much worse the best kept child is than the best child in log10 rank (``regret_log10``,
ranks capped at 100,000), and the share of the generation's top-100 hits that were kept
(``hits_kept``, generations with no hit excluded). Means over generations with
run-resampled 95% intervals, per model, rule and ``k``.

Usage (PowerShell):

    python scripts/preselection_offline.py `
        --traces "traces/batch/traces/rq1_A1/ea_llm_self_adaptive_api_*_run*_*.json" `
                 "traces/batch/traces/rq1_A4/ea_llm_self_adaptive_api_*_run*_*.json" `
                 "traces/batch/traces/rq1_A5/ea_llm_self_adaptive_api_*_run*_*.json" `
        --output traces/preselection_offline [--draws 2000] [--tie-draws 100] [--seed 0]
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

from contexto_solver.calibration_feedback import HIT_RANK
from contexto_solver.rq1.reader import ALL_INVALID_RANK, extract_individuals, load_trace, run_config

RULES = ("self_report", "history_predictor", "random", "perfect")
RANK_CAP = 100_000
MIN_TRAIN_ROWS = 50
OPERATORS = ("s_mutation", "m_mutation", "ml_mutation", "l_mutation")


# --- history predictor (the same fit as scripts/cross_assessment_analysis.py) -------------


def _features(stated: float, parent_rank: int | None, generation: Any, operator: str | None, n_words: int) -> list[float]:
    gen = float(generation) if isinstance(generation, (int, float)) else 0.0
    log_parent = math.log10(parent_rank + 1.0) if isinstance(parent_rank, int) and parent_rank > 0 else math.log10(1e4)
    ops = [1.0 if operator == name else 0.0 for name in OPERATORS]
    return [1.0, stated, log_parent, gen / 10.0, float(n_words)] + ops


def _fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iterations: int = 50) -> np.ndarray:
    """Logistic regression (linear in the features) by Newton's method with a small L2 penalty."""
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


# --- rows ---------------------------------------------------------------------------------


def load_rows(trace_paths: list[str]) -> dict[str, list[dict[str, Any]]]:
    """Every graded child of every run, keyed by model, in trace order."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for path in trace_paths:
        events = load_trace(path)
        config = run_config(events)
        model = config.raw.get("llm_model") or "unknown"
        for ind in extract_individuals(events, trace_file=Path(path).name):
            rank = ind.best_proposed_rank if ind.best_proposed_rank is not None else (
                ALL_INVALID_RANK if ind.proposed_all_invalid else None)
            if ind.predicted_closeness is None or rank is None or ind.generation is None:
                continue
            by_model.setdefault(model, []).append({
                "trace_file": Path(path).name,
                "game_number": config.game_number,
                "generation": ind.generation,
                "key": (Path(path).name, ind.event_index),
                "stated": float(ind.predicted_closeness),
                "rank": int(rank),
                "hit": int(rank <= HIT_RANK),
                "features": _features(float(ind.predicted_closeness), ind.parent_rank, ind.generation,
                                      ind.operator, len(ind.proposed_words)),
            })
    return by_model


def history_predictions(rows: list[dict[str, Any]]) -> dict[tuple[str, Any], float]:
    """Predicted top-100 chance for every child, from a fit on the other games of the same model."""
    out: dict[tuple[str, Any], float] = {}
    for game in sorted({r["game_number"] for r in rows}):
        train = [r for r in rows if r["game_number"] != game]
        test = [r for r in rows if r["game_number"] == game]
        if len(train) < MIN_TRAIN_ROWS or not test:
            continue
        X = np.asarray([r["features"] for r in train])
        y = np.asarray([r["hit"] for r in train], dtype=float)
        w = _fit_logistic(X, y)
        for r, p in zip(test, _predict(w, np.asarray([r["features"] for r in test]))):
            out[r["key"]] = float(p)
    return out


def generations(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    groups: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["trace_file"], r["generation"]), []).append(r)
    return [g for g in groups.values() if len(g) >= 2]


# --- one generation, one rule, one k ------------------------------------------------------


def _scores(children: list[dict[str, Any]], rule: str, rng: np.random.Generator) -> np.ndarray:
    if rule == "self_report":
        base = np.asarray([c["stated"] for c in children])
    elif rule == "history_predictor":
        base = np.asarray([c["history"] for c in children])
    elif rule == "perfect":
        base = -np.asarray([c["rank"] for c in children], dtype=float)
    elif rule == "random":
        base = np.zeros(len(children))
    else:
        raise ValueError(rule)
    # Random tie-breaking: a tiny jitter that never reorders distinct scores.
    return base + rng.random(len(children)) * 1e-9


def outcomes(children: list[dict[str, Any]], rule: str, k: int, rng: np.random.Generator, tie_draws: int) -> dict[str, float | None]:
    ranks = np.asarray([c["rank"] for c in children], dtype=float)
    best = float(ranks.min())
    hits = int(sum(c["hit"] for c in children))
    retained: list[float] = []
    regret: list[float] = []
    kept_hits: list[float] = []
    for _ in range(tie_draws):
        order = np.argsort(-_scores(children, rule, rng), kind="stable")
        kept = order[:k]
        kept_ranks = ranks[kept]
        retained.append(1.0 if kept_ranks.min() == best else 0.0)
        regret.append(math.log10(min(kept_ranks.min(), RANK_CAP) + 1.0) - math.log10(min(best, RANK_CAP) + 1.0))
        if hits:
            kept_hits.append(sum(children[i]["hit"] for i in kept) / hits)
    return {
        "retained_best": float(np.mean(retained)),
        "regret_log10": float(np.mean(regret)),
        "hits_kept": float(np.mean(kept_hits)) if kept_hits else None,
    }


# --- aggregation --------------------------------------------------------------------------


def _mean_ci(values: list[tuple[str, float]], draws: int, rng: np.random.Generator) -> dict[str, Any]:
    """Mean over generations with a 95% interval from resampling complete runs."""
    clusters: dict[str, list[float]] = {}
    for run, v in values:
        clusters.setdefault(run, []).append(v)
    keys = sorted(clusters)
    observed = float(np.mean([v for _, v in values])) if values else None
    samples: list[float] = []
    for _ in range(draws):
        picks = rng.integers(0, len(keys), size=len(keys))
        pooled = [v for i in picks for v in clusters[keys[i]]]
        if pooled:
            samples.append(float(np.mean(pooled)))
    if not samples:
        return {"observed": observed, "ci95_low": None, "ci95_high": None, "n_runs": len(keys), "n": len(values)}
    return {"observed": observed, "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)), "n_runs": len(keys), "n": len(values)}


def analyze(by_model: dict[str, list[dict[str, Any]]], draws: int, tie_draws: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    result: dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "draws": draws, "tie_draws": tie_draws, "seed": seed, "hit_rank": HIT_RANK, "rank_cap": RANK_CAP,
        "rule": "each rule keeps the k highest-scoring children of a generation; outcomes compare the kept set with the whole generation",
        "models": {},
    }
    for model, rows in sorted(by_model.items()):
        preds = history_predictions(rows)
        for r in rows:
            r["history"] = preds.get(r["key"])
        gens = [g for g in generations(rows) if all(c["history"] is not None for c in g)]
        sizes = sorted({len(g) for g in gens})
        usual = max(sizes, key=lambda n: sum(1 for g in gens if len(g) == n)) if gens else None
        per_gen: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for g in gens:
            n = len(g)
            for rule in RULES:
                for k in range(1, n):
                    o = outcomes(g, rule, k, rng, tie_draws if rule in ("self_report", "random", "perfect") else 1)
                    o["run"] = g[0]["trace_file"]; o["n_children"] = n
                    per_gen.setdefault((rule, k), []).append(o)
        tied_at_top = float(np.mean([
            1.0 if sorted((c["stated"] for c in g), reverse=True)[0] == sorted((c["stated"] for c in g), reverse=True)[1] else 0.0
            for g in gens])) if gens else None
        distinct = float(np.mean([len({round(c["stated"], 3) for c in g}) for g in gens])) if gens else None
        table: dict[str, Any] = {}
        table_usual: dict[str, Any] = {}
        for (rule, k), items in sorted(per_gen.items()):
            entry = {"n_generations": len(items),
                     "mean_children": float(np.mean([o["n_children"] for o in items]))}
            for metric in ("retained_best", "regret_log10", "hits_kept"):
                vals = [(o["run"], o[metric]) for o in items if o[metric] is not None]
                entry[metric] = _mean_ci(vals, draws, rng)
            table.setdefault(rule, {})[str(k)] = entry
            only = [o for o in items if o["n_children"] == usual]
            if only:
                e2 = {"n_generations": len(only)}
                for metric in ("retained_best", "regret_log10", "hits_kept"):
                    vals = [(o["run"], o[metric]) for o in only if o[metric] is not None]
                    e2[metric] = _mean_ci(vals, draws, rng)
                table_usual.setdefault(rule, {})[str(k)] = e2
        # Paired differences against random at the same k (per generation, then run-resampled).
        diffs: dict[str, Any] = {}
        for rule in ("self_report", "history_predictor", "perfect"):
            for k in sorted({kk for (rr, kk) in per_gen if rr == rule}):
                a = per_gen[(rule, k)]; b = per_gen[("random", k)]
                vals = [(x["run"], x["retained_best"] - y["retained_best"]) for x, y in zip(a, b)]
                diffs.setdefault(rule, {})[str(k)] = _mean_ci(vals, draws, rng)
        result["models"][model] = {
            "n_rows": len(rows), "n_generations": len(gens), "generation_sizes": sizes,
            "usual_generation_size": usual,
            "table_usual_size": table_usual,
            "runs": len({r["trace_file"] for r in rows}),
            "share_generations_top_two_stated_tied": tied_at_top,
            "mean_distinct_stated_per_generation": distinct,
            "table": table,
            "retained_best_minus_random": diffs,
        }
    return result


# --- output -------------------------------------------------------------------------------


def write_outputs(result: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out_dir / "table.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "rule", "k_kept", "n_generations", "mean_children",
                    "retained_best", "retained_low", "retained_high",
                    "regret_log10", "regret_low", "regret_high",
                    "hits_kept", "hits_low", "hits_high",
                    "retained_minus_random", "diff_low", "diff_high"])
        for model, m in result["models"].items():
            for rule, byk in m["table"].items():
                for k, e in byk.items():
                    d = m["retained_best_minus_random"].get(rule, {}).get(k, {})
                    w.writerow([model, rule, k, e["n_generations"], f"{e['mean_children']:.2f}",
                                *_three(e["retained_best"]), *_three(e["regret_log10"]), *_three(e["hits_kept"]),
                                *(_three(d) if d else ("", "", ""))])


def _three(e: dict[str, Any] | None) -> tuple[str, str, str]:
    if not e or e.get("observed") is None:
        return ("", "", "")
    f = lambda v: "" if v is None else f"{v:.3f}"
    return (f(e["observed"]), f(e["ci95_low"]), f(e["ci95_high"]))


def _print(result: dict[str, Any]) -> None:
    for model, m in result["models"].items():
        usual = m.get("usual_generation_size") or 6
        half = str(max(1, usual // 2))
        print(f"\n{model}: {m['runs']} runs, {m['n_generations']} generations, usually {usual} children per generation, "
              f"top two stated chances tied in {100 * (m['share_generations_top_two_stated_tied'] or 0):.0f}% of generations")
        print(f"  keeping {half} children per generation (mean over generations, 95% interval over runs):")
        print(f"  {'rule':<20}{'best child kept':>22}{'regret log10 rank':>22}{'hits kept':>22}{'kept minus random':>22}")
        fmt = lambda x: (f"{x['observed']:.2f} [{x['ci95_low']:.2f}, {x['ci95_high']:.2f}]"
                         if x and x.get("observed") is not None and x.get("ci95_low") is not None else "-")
        for rule in RULES:
            e = m["table"].get(rule, {}).get(half)
            if not e:
                continue
            d = m["retained_best_minus_random"].get(rule, {}).get(half)
            print(f"  {rule:<20}{fmt(e['retained_best']):>22}{fmt(e['regret_log10']):>22}{fmt(e['hits_kept']):>22}{(fmt(d) if d else '-'):>22}")
        print(f"  best child kept, by number of children kept (generations of {usual} children only):")
        for rule in RULES:
            row = []
            for k in range(1, usual):
                e = m["table_usual_size"].get(rule, {}).get(str(k))
                row.append(f"k={k}: {e['retained_best']['observed']:.2f}" if e else f"k={k}: -")
            print(f"    {rule:<20}" + "  ".join(row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--traces", nargs="+", required=True, help="Trace path(s) or glob(s) of the stored runs.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--draws", type=int, default=2000, help="Run-resampling draws for the intervals.")
    parser.add_argument("--tie-draws", type=int, default=100, help="Random tie-breaks averaged per generation.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    paths = sorted({p for pattern in args.traces for p in glob.glob(pattern)})
    if not paths:
        print("No traces matched.", file=sys.stderr)
        return 2
    by_model = load_rows(paths)
    result = analyze(by_model, args.draws, args.tie_draws, args.seed)
    result["n_traces"] = len(paths)
    write_outputs(result, Path(args.output))
    _print(result)
    print(f"\nWrote {Path(args.output) / 'summary.json'} and table.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
