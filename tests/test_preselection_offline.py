"""Checks for scripts/preselection_offline.py on hand-made generations."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from preselection_offline import analyze, outcomes  # noqa: E402


def _child(stated: float, rank: int, history: float | None = None) -> dict:
    return {"stated": stated, "rank": rank, "hit": int(rank <= 100), "history": history if history is not None else stated}


class OutcomeTests(unittest.TestCase):
    def setUp(self) -> None:
        # Six children: the stated chance orders them exactly as the true rank does.
        self.children = [_child(0.9, 5), _child(0.7, 50), _child(0.5, 400), _child(0.3, 2000), _child(0.2, 9000), _child(0.1, 30000)]
        self.rng = np.random.default_rng(0)

    def test_perfect_keeps_the_best_child_with_no_regret(self) -> None:
        for k in range(1, 6):
            o = outcomes(self.children, "perfect", k, self.rng, tie_draws=5)
            self.assertEqual(o["retained_best"], 1.0)
            self.assertEqual(o["regret_log10"], 0.0)

    def test_informative_self_report_keeps_the_best_child(self) -> None:
        o = outcomes(self.children, "self_report", 3, self.rng, tie_draws=5)
        self.assertEqual(o["retained_best"], 1.0)
        self.assertEqual(o["hits_kept"], 1.0)

    def test_reversed_self_report_loses_the_best_child(self) -> None:
        reversed_children = [_child(1.0 - c["stated"], c["rank"]) for c in self.children]
        o = outcomes(reversed_children, "self_report", 3, self.rng, tie_draws=5)
        self.assertEqual(o["retained_best"], 0.0)
        self.assertAlmostEqual(o["regret_log10"], np.log10(2001) - np.log10(6), places=6)
        self.assertEqual(o["hits_kept"], 0.0)

    def test_random_keeps_the_best_child_about_k_over_n(self) -> None:
        o = outcomes(self.children, "random", 3, self.rng, tie_draws=4000)
        self.assertAlmostEqual(o["retained_best"], 0.5, delta=0.04)

    def test_all_tied_self_report_behaves_like_random(self) -> None:
        tied = [_child(0.4, c["rank"]) for c in self.children]
        o = outcomes(tied, "self_report", 3, self.rng, tie_draws=4000)
        self.assertAlmostEqual(o["retained_best"], 0.5, delta=0.04)

    def test_hits_kept_is_none_without_a_hit(self) -> None:
        none_hit = [_child(0.5, 500), _child(0.4, 800)]
        o = outcomes(none_hit, "random", 1, self.rng, tie_draws=3)
        self.assertIsNone(o["hits_kept"])


class AnalyzeTests(unittest.TestCase):
    def test_analyze_builds_tables_per_model(self) -> None:
        rng = np.random.default_rng(1)
        rows = []
        for game in range(1, 11):
            for run in range(2):
                trace = f"g{game}_r{run}.json"
                for gen in range(1, 4):
                    for i in range(6):
                        rank = int(rng.integers(1, 5000))
                        stated = float(np.clip(0.9 - np.log10(rank) / 5 + rng.normal(0, 0.1), 0.01, 0.99))
                        rows.append({"trace_file": trace, "game_number": game, "generation": gen, "key": (trace, gen * 10 + i),
                                     "stated": stated, "rank": rank, "hit": int(rank <= 100),
                                     "features": [1.0, stated, np.log10(rank + 1), gen / 10, 3.0, 1.0, 0.0, 0.0, 0.0]})
        result = analyze({"toy": rows}, draws=50, tie_draws=5, seed=0)
        m = result["models"]["toy"]
        self.assertEqual(m["usual_generation_size"], 6)
        self.assertEqual(m["n_generations"], 60)
        perfect = m["table"]["perfect"]["3"]["retained_best"]["observed"]
        self.assertEqual(perfect, 1.0)
        self.assertGreater(m["table"]["history_predictor"]["3"]["retained_best"]["observed"],
                           m["table"]["random"]["3"]["retained_best"]["observed"])
        self.assertIn("3", m["retained_best_minus_random"]["self_report"])


if __name__ == "__main__":
    unittest.main()
