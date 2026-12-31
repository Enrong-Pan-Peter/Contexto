"""Cross-model assessment of stored proposals: extraction, prompt, dry run, analysis (mocks only)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from contexto_solver.self_report import SELF_REPORT_BLOCK
from scripts import cross_assessment as X
from scripts import cross_assessment_analysis as XA
from tests.test_calibration_feedback_rerun import _trace


class ExtractionTests(unittest.TestCase):
    def test_proposals_and_prompt(self) -> None:
        proposals, skips = X.extract_proposals(_trace(), "t.json")
        self.assertEqual([p.child_id for p in proposals], ["c1", "c2"])
        self.assertEqual(skips, {})
        first = proposals[0]
        self.assertEqual(first.proposed_words, ("stage", "period", "zzq"))
        self.assertEqual(first.outcome_rank, 57)
        self.assertEqual(first.stated_chance, 0.6)
        prompt = X.assessment_prompt(first)
        self.assertNotIn(SELF_REPORT_BLOCK, prompt)
        self.assertIn('"words": ["stage", "period", "zzq"]', prompt)
        self.assertIn("Do not propose words yourself", prompt)
        self.assertNotIn("probability", prompt.lower())


class DryRunAndAnalysisTests(unittest.TestCase):
    def test_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "t.json"
            trace_path.write_text(json.dumps(_trace()), encoding="utf-8")
            for assessor in ("alpha", "beta"):
                result = X.run_assessment([str(trace_path)], assessor=assessor, per_trace=10, seed=0,
                                          client_factory=lambda model: X.MockAssessor())
                self.assertEqual(result["metadata"]["total_records"], 2)
                X.write_outputs(result, Path(tmp) / assessor)
            resumed = X.run_assessment([str(trace_path)], assessor="alpha", per_trace=10, seed=0,
                                       client_factory=lambda model: X.MockAssessor(),
                                       existing_records=result["records"])
            self.assertEqual(resumed["metadata"]["traces"][0]["resumed"], 2)
            records = XA.load_records([str(Path(tmp) / "*" / "cross_assessment_records.json")])
            self.assertEqual(len(records), 4)
            summary = XA.analyze(records, XA.history_rows([str(trace_path)]), draws=10, seed=0)
            block = summary["proposers"]["qwen3:14b"]
            self.assertEqual(block["n_proposals"], 2)
            self.assertIn("original", block["sources"])
            self.assertIn("alpha", block["sources"])
            self.assertIn("running_hit_rate", block["sources"])  # c2 has one earlier graded proposal
            XA.write_outputs(summary, Path(tmp) / "analysis")
            self.assertTrue((Path(tmp) / "analysis" / "table.csv").exists())


if __name__ == "__main__":
    unittest.main()
