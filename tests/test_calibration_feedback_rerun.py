"""Calibration-feedback conditions in the stored-prompt re-run (offline, mocks only).

Synthetic trace: two stored mutation calls. The first child's proposed words are
graded in the trace, so the second call has a record of one proposal; the first
call has none. Checks the record is rebuilt from earlier events only, the block
sits between the parent rationale and the self-report request, record-less
events are skipped under the feedback conditions, every proposed word is graded
when asked, and a resumed run does not repeat finished calls.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from contexto_solver.self_report import SELF_REPORT_BLOCK
from scripts import rq2_replay as R
from tests.test_rq2_replay import _mutation_event, _run_config_event


def _graded_child(generation: int, child_id: str, words: list[str], ranks: list[int | None], chance: float) -> list[dict[str, Any]]:
    """An OPERATOR_SAMPLED event whose raw JSON lists ``words``, followed by its GUESS events."""
    event = _mutation_event(generation, child_id, ["seed"], f"reason for {child_id}")
    event["details"]["self_report"]["predicted_closeness"] = chance
    event["details"]["self_report"]["self_report_raw"] = json.dumps({"name": "x", "words": words})
    name = event["details"]["child_hypothesis_name"]
    guesses = []
    for word, rank in zip(words, ranks):
        if rank is None:
            guesses.append({"generation": generation, "event": "SKIP_INVALID_GUESS", "details": {"word": word, "hypothesis": name}})
        else:
            guesses.append({"generation": generation, "event": "GUESS",
                            "details": {"word": word, "rank": rank, "hypothesis": name, "best_word": word, "best_rank": rank, "total_guesses": 1}})
    return [event] + guesses


def _trace() -> list[dict[str, Any]]:
    first = _graded_child(1, "c1", ["stage", "period", "zzq"], [1742, 57, None], 0.6)
    second = _graded_child(2, "c2", ["era"], [12], 0.9)
    return [_run_config_event()] + first + second


class RecordRebuildTests(unittest.TestCase):
    def test_record_uses_only_earlier_graded_proposals(self) -> None:
        events, _skips = R.extract_events(_trace(), "t.json")
        self.assertEqual([e.child_id for e in events], ["c1", "c2"])
        self.assertEqual(events[0].record, [])
        self.assertEqual(len(events[1].record), 1)
        entry = events[1].record[0]
        self.assertEqual((entry.word, entry.rank, entry.stated_chance), ("period", 57, 0.6))
        self.assertEqual(entry.reason, "reason for c1")

    def test_feedback_prompts_sit_between_rationale_and_self_report(self) -> None:
        events, _ = R.extract_events(_trace(), "t.json")
        prompts_first = R.build_arm_prompts(events[0], seed=0)
        for arm in R.FEEDBACK_ARMS:
            self.assertIsNone(prompts_first[arm])
        prompts_second = R.build_arm_prompts(events[1], seed=0)
        self.assertEqual(prompts_second["genuine"], events[1].stored_prompt)
        for arm, mode in R.FEEDBACK_ARMS.items():
            prompt = prompts_second[arm]
            self.assertIsNotNone(prompt)
            self.assertTrue(prompt.startswith(events[1].base_prompt + events[1].genuine_block))
            self.assertTrue(prompt.endswith(SELF_REPORT_BLOCK))
            inserted = prompt[len(events[1].base_prompt + events[1].genuine_block): -len(SELF_REPORT_BLOCK)]
            self.assertTrue(inserted.startswith("\n"))
        self.assertIn("1 earlier proposal of yours was graded", prompts_second["record_summary"])
        self.assertIn('"period" you stated 60%, rank 57', prompts_second["record_events"])
        self.assertIn('"period": "reason for c1"', prompts_second["reasons"])
        self.assertIn('"period" (rank 57): "reason for c1"', prompts_second["reasons_outcomes"])


class DryRunTests(unittest.TestCase):
    def _run(self, trace_dir: Path, **kwargs: Any) -> dict[str, Any]:
        return R.run_replay(
            [str(trace_dir / "t.json")],
            events_per_trace=40,
            seed=0,
            client_factory=lambda provider, model: R.MockLLMClient(),
            grader=R.MockGrader(),
            **kwargs,
        )

    def test_skips_record_less_events_and_grades_every_word(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp)
            (trace_dir / "t.json").write_text(json.dumps(_trace()), encoding="utf-8")
            result = self._run(trace_dir, arms=("genuine", "record_summary"), grade_all_proposed=True)
            arms = [(r["child_id"], r["arm"]) for r in result["records"]]
            self.assertEqual(arms, [("c1", "genuine"), ("c2", "genuine"), ("c2", "record_summary")])
            self.assertEqual(result["metadata"]["traces"][0]["skipped_no_record"], 1)
            for record in result["records"]:
                self.assertEqual(len(record["proposed_word_ranks"]), 3)
                self.assertIsNotNone(record["best_proposed_rank"])
                self.assertEqual(record["best_proposed_rank"], min(record["proposed_word_ranks"].values()))
                self.assertEqual(record["realized_rank"], record["proposed_word_ranks"][record["proposed_word"]])
            second = [r for r in result["records"] if r["child_id"] == "c2"][0]
            self.assertEqual((second["record_n"], second["record_mean_stated_pct"], second["record_hit_pct"]), (1, 60, 100))
            self.assertEqual(second["llm_model"], "qwen3:14b")

    def test_resume_keeps_existing_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp)
            (trace_dir / "t.json").write_text(json.dumps(_trace()), encoding="utf-8")
            first = self._run(trace_dir, arms=("genuine",))
            resumed = self._run(trace_dir, arms=("genuine", "record_events"), existing_records=first["records"])
            self.assertEqual(resumed["metadata"]["traces"][0]["resumed"], 2)
            arms = sorted((r["child_id"], r["arm"]) for r in resumed["records"])
            self.assertEqual(arms, [("c1", "genuine"), ("c2", "genuine"), ("c2", "record_events")])

    def test_checkpoint_called_per_trace_and_outputs_written(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp)
            (trace_dir / "t.json").write_text(json.dumps(_trace()), encoding="utf-8")
            seen: list[int] = []
            result = self._run(trace_dir, arms=("record_reversed",), checkpoint=lambda partial: seen.append(len(partial["records"])))
            self.assertEqual(seen, [1])
            json_path, csv_path = R.write_outputs(result, trace_dir / "out")
            self.assertTrue(json_path.exists() and csv_path.exists())
            header = csv_path.read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("best_proposed_rank", header)
            self.assertIn("record_hit_pct", header)



class AnalysisTests(unittest.TestCase):
    def test_analysis_runs_on_dry_run_records(self) -> None:
        from scripts import calibration_feedback_analysis as A

        with tempfile.TemporaryDirectory() as tmp:
            trace_dir = Path(tmp)
            (trace_dir / "t.json").write_text(json.dumps(_trace()), encoding="utf-8")
            result = R.run_replay(
                [str(trace_dir / "t.json")], events_per_trace=40, seed=0,
                client_factory=lambda provider, model: R.MockLLMClient(), grader=R.MockGrader(),
                arms=("genuine", "genuine_resample", "record_summary", "reasons_outcomes"), grade_all_proposed=True,
            )
            R.write_outputs(result, trace_dir / "out")
            records = A.load_records([str(trace_dir / "out" / "rq2_replay_records.json")])
            summary = A.analyze(records, draws=20, seed=0)
            model = summary["models"]["qwen3:14b"]
            self.assertEqual(model["n_events"], 2)
            for condition in ("record_summary", "reasons_outcomes", "genuine_resample"):
                stats_ = model["conditions"][condition]
                self.assertEqual(stats_["n_pairs"], 2 if condition == "genuine_resample" else 1)  # only c2 had a record
                self.assertIn("shift_mean", stats_)
                self.assertIn("brier_copy_the_number", stats_)
                self.assertIn("rank_diff_hl", stats_)
            A.write_outputs(summary, trace_dir / "analysis")
            self.assertTrue((trace_dir / "analysis" / "conditions.csv").exists())


if __name__ == "__main__":
    unittest.main()
