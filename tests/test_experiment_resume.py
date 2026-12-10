"""Resume after a job killed mid-write: the CSV sibling recovers the completed runs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from contexto_solver import experiment as E


def _row(game: int, run_index: int, error: str | None = None) -> dict:
    return {
        "solver": "llm", "method": "llm_only", "mode": "api", "game": "api", "game_number": game, "target": None,
        "run_index": run_index, "solved": error is None, "answer": "fever" if error is None else None,
        "best_word": "fever", "best_rank": 1, "total_guesses": 120, "generations": 120,
        "trace_path": f"traces/x/llm_only_api_{game}_run{run_index + 1}.json", "archive_occupancy": None,
        "placement_cache_hit_rate": None, "self_report": True, "mapelites_sigma_mode": None,
        "mapelites_ranked_context_k": None, "final_archive_sigma_s": None, "final_archive_sigma_m": None,
        "final_archive_sigma_ml": None, "final_archive_sigma_l": None, "error": error, "llm_provider": "ollama",
        "llm_model": "qwen3:14b", "alignment": "api_unknown",
    }


class ResumeTests(unittest.TestCase):
    def test_empty_json_falls_back_to_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "A2_llm_only_game1303.json"
            rows = [_row(1303, 0), _row(1303, 1)]
            E._write_csv(out.with_suffix(".csv"), rows)
            out.write_text("", encoding="utf-8")  # what a kill mid-write leaves behind
            recovered = E._load_existing_rows(out)
            self.assertEqual([(r["game_number"], r["run_index"]) for r in recovered], [(1303, 0), (1303, 1)])
            self.assertEqual({E._completed_key(r) for r in recovered}, {(None, 1303, 0), (None, 1303, 1)})
            self.assertTrue(all(r["solved"] is True for r in recovered))
            self.assertEqual(E._aggregate(recovered)["solved_runs"], 2)

    def test_intact_json_is_used_and_failed_rows_are_retried(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "summary.json"
            rows = [_row(1303, 0), _row(1303, 1, error="ConnectionError: boom")]
            E._write_json_atomically(out, {"metadata": {}, "aggregate": {}, "runs": rows})
            self.assertFalse(out.with_suffix(".json.tmp").exists())
            recovered = E._load_existing_rows(out)
            self.assertEqual([r["run_index"] for r in recovered], [0])

    def test_missing_summary_means_fresh_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(E._load_existing_rows(Path(tmp) / "none.json"), [])


if __name__ == "__main__":
    unittest.main()
