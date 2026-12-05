"""Tests for the calibration-feedback block and its wiring into the live methods.

The block is the operator's own record of stated chances against returned
ranks. These tests check the wording rules (facts only, no decimals, nothing
the operator prompt guard rejects), the scoring of the record (best proposed
word, all-invalid counts as a miss), that ``off`` and an empty record leave
every prompt byte-identical, and that the self-adaptive mutation path fills the
record from graded children and appends the block in the right place.
"""

from __future__ import annotations

import json
import unittest

import numpy as np

from contexto_solver.calibration_feedback import (
    EVENTS_SHOWN,
    MODES,
    GradedProposal,
    feedback_block,
    proposal_from_outcome,
    sanitize_quoted_text,
    summarize_record,
    template_hash,
)
from contexto_solver.hypothesis import Hypothesis
from contexto_solver.llm_client import LLMClient
from contexto_solver.logger import Logger
from contexto_solver.methods.ea_llm_self_adaptive import EALLMSelfAdaptiveConfig, EALLMSelfAdaptiveMethod
from contexto_solver.methods.llm_only import LLMOnlyConfig, LLMOnlyMethod
from contexto_solver.operators import OPERATOR_PROMPTS, OPERATORS, assert_prompt_has_no_sigma_leak, initial_sigma
from contexto_solver.self_report import SELF_REPORT_BLOCK

RECORD = [
    GradedProposal("stage", 1742, 0.4, "top500", "Period suggests a span of time."),
    GradedProposal("period", 57, 0.6, "top100", "The probability is 0.25 that sigma matters."),
    GradedProposal(None, None, 0.3, "beyond", ""),
    GradedProposal("era", 12, 0.9, "top10", "Era is close to period."),
]


class RecordSummaryTests(unittest.TestCase):
    def test_counts_best_word_hits_and_all_invalid_as_miss(self) -> None:
        summary = summarize_record(RECORD)
        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["hits"], 2)  # 57 and 12 are within the top 100; None is a miss
        self.assertEqual(summary["hit_pct"], 50)
        self.assertEqual(summary["mean_stated_pct"], 55)  # (0.4 + 0.6 + 0.3 + 0.9) / 4

    def test_empty_record(self) -> None:
        self.assertEqual(summarize_record([])["n"], 0)


class BlockWordingTests(unittest.TestCase):
    def test_off_and_empty_give_no_block(self) -> None:
        for mode in MODES:
            block, meta = feedback_block([], mode)
            self.assertEqual(block, "")
            self.assertEqual(meta["n_graded"], 0)
        block, meta = feedback_block(RECORD, "off")
        self.assertEqual(block, "")

    def test_summary_states_the_three_numbers(self) -> None:
        block, meta = feedback_block(RECORD, "summary")
        self.assertTrue(block.startswith("\n"))
        self.assertIn("4 earlier proposals of yours were graded", block)
        self.assertIn("stated on average a 55% chance", block)
        self.assertIn("and 50% of those best words actually were", block)
        self.assertEqual(meta["mean_stated_pct"], 55)
        self.assertEqual(meta["hit_pct"], 50)
        self.assertEqual(len(meta["block_hash"]), 16)

    def test_reversed_swaps_the_two_percentages(self) -> None:
        block, _meta = feedback_block(RECORD, "reversed")
        self.assertIn("stated on average a 50% chance", block)
        self.assertIn("and 55% of those best words actually were", block)

    def test_events_lists_recent_proposals_oldest_first(self) -> None:
        block, _meta = feedback_block(RECORD, "events")
        self.assertIn('"stage" you stated 40%, rank 1742', block)
        self.assertIn("no valid word, you stated 30%", block)
        self.assertIn('"era" you stated 90%, rank 12', block)
        self.assertLess(block.index('"stage"'), block.index('"era"'))
        long_record = [GradedProposal(f"w{i}", 10 * i + 1, 0.5) for i in range(EVENTS_SHOWN + 5)]
        block, _meta = feedback_block(long_record, "events")
        self.assertNotIn('"w0"', block)
        self.assertIn(f'"w{EVENTS_SHOWN + 4}"', block)

    def test_reasons_with_and_without_outcomes(self) -> None:
        without, _ = feedback_block(RECORD, "reasons")
        self.assertIn('"era": "Era is close to period."', without)
        self.assertNotIn("rank 12", without)
        with_outcomes, _ = feedback_block(RECORD, "reasons_outcomes")
        self.assertIn('"era" (rank 12): "Era is close to period."', with_outcomes)
        self.assertIn("no valid word", with_outcomes)

    def test_single_proposal_wording(self) -> None:
        block, _ = feedback_block(RECORD[:1], "summary")
        self.assertIn("1 earlier proposal of yours was graded", block)

    def test_blocks_pass_the_operator_prompt_guard(self) -> None:
        # Frozen-uniform sigma is 0.25 on every operator: no "0.25", "sigma" or
        # "probability" may appear in any block, including quoted reasons.
        sigma = initial_sigma()
        client = LLMClient(provider="ollama", api_key="ollama", model="test-model")
        parent = Hypothesis(category_name="time", description="spans", words_tried={"span": 900})
        for mode in MODES[1:]:
            block, _ = feedback_block(RECORD, mode)
            self.assertNotIn("0.25", block)
            self.assertNotIn("probability", block.lower())
            self.assertNotIn("sigma", block.lower())
            for operator in OPERATORS:
                prompt = client.build_operator_mutation_prompt(
                    OPERATOR_PROMPTS[operator], parent, all_guesses={"span"},
                    self_report_block=SELF_REPORT_BLOCK, calibration_feedback_block=block,
                )
                assert_prompt_has_no_sigma_leak(prompt, sigma, operator)

    def test_sanitize_quoted_text(self) -> None:
        self.assertEqual(
            sanitize_quoted_text("The probability is 0.25 and probabilities of 0.5 with sigma  tails"),
            "The chance is 25% and chances of 50% with spread tails",
        )

    def test_unknown_mode_rejected(self) -> None:
        with self.assertRaises(ValueError):
            feedback_block(RECORD, "loud")

    def test_template_hash_is_stable(self) -> None:
        self.assertEqual(template_hash(), template_hash())
        self.assertEqual(len(template_hash()), 16)


class ProposalFromOutcomeTests(unittest.TestCase):
    def test_best_graded_word(self) -> None:
        entry = proposal_from_outcome(
            words=["a", "b", "c"], ranks={"a": 500, "c": 20}, invalid={"b"},
            stated_chance=0.7, stated_bucket="top100", reason="r",
        )
        self.assertEqual((entry.word, entry.rank, entry.stated_chance), ("c", 20, 0.7))

    def test_all_invalid_is_recorded_as_a_miss(self) -> None:
        entry = proposal_from_outcome(
            words=["zzq", "zzr"], ranks={}, invalid={"zzq", "zzr"},
            stated_chance=0.7, stated_bucket=None, reason=None,
        )
        self.assertIsNotNone(entry)
        self.assertIsNone(entry.rank)

    def test_ungraded_or_unparsed_is_skipped(self) -> None:
        self.assertIsNone(proposal_from_outcome(words=["a"], ranks={}, invalid=set(), stated_chance=0.7,
                                                stated_bucket=None, reason=None))
        self.assertIsNone(proposal_from_outcome(words=["a"], ranks={"a": 3}, invalid=set(), stated_chance=None,
                                                stated_bucket=None, reason=None))


class PromptPlacementTests(unittest.TestCase):
    def test_block_sits_between_parent_rationale_and_self_report(self) -> None:
        client = LLMClient(provider="ollama", api_key="ollama", model="test-model")
        parent = Hypothesis(category_name="plants", description="green things", words_tried={"shrub": 42})
        block, _ = feedback_block(RECORD, "summary")
        prompt = client.build_operator_mutation_prompt(
            OPERATOR_PROMPTS[OPERATORS[0]], parent, all_guesses={"shrub"},
            rationale_inheritance_block="\nPARENT_RATIONALE", self_report_block=SELF_REPORT_BLOCK,
            calibration_feedback_block=block,
        )
        self.assertLess(prompt.index("PARENT_RATIONALE"), prompt.index("Your record so far"))
        self.assertLess(prompt.index("Your record so far"), prompt.index(SELF_REPORT_BLOCK))
        self.assertTrue(prompt.endswith(SELF_REPORT_BLOCK))

    def test_default_argument_leaves_prompt_unchanged(self) -> None:
        client = LLMClient(provider="ollama", api_key="ollama", model="test-model")
        parent = Hypothesis(category_name="plants", description="green things", words_tried={"shrub": 42})
        before = client.build_operator_mutation_prompt(OPERATOR_PROMPTS[OPERATORS[0]], parent, all_guesses={"shrub"})
        after = client.build_operator_mutation_prompt(
            OPERATOR_PROMPTS[OPERATORS[0]], parent, all_guesses={"shrub"}, calibration_feedback_block="",
        )
        self.assertEqual(before, after)


class _FakeGame:
    """Ranks come from a fixed table; unknown words are invalid (-1)."""

    def __init__(self, table: dict[str, int]) -> None:
        self.table = table
        self.guesses: dict[str, int] = {}

    def guess(self, word: str) -> int:
        rank = self.table.get(word, -1)
        if rank > 0:
            self.guesses[word] = rank
        return rank

    def total_guesses(self) -> int:
        return len(self.guesses)

    def best_so_far(self) -> tuple[str | None, int | None]:
        if not self.guesses:
            return None, None
        best = min(self.guesses, key=self.guesses.get)
        return best, self.guesses[best]

    def is_solved(self) -> bool:
        return any(rank == 1 for rank in self.guesses.values())


class _FakeLLM(LLMClient):
    """Returns scripted proposals and remembers every prompt it was given."""

    def __init__(self, replies: list[dict]) -> None:
        super().__init__(provider="ollama", api_key="ollama", model="test-model")
        self.replies = list(replies)
        self.prompts: list[str] = []

    def complete_json_prompt_with_raw(self, prompt: str):  # type: ignore[override]
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        return reply, json.dumps(reply)


def _self_adaptive(mode: str, llm: _FakeLLM, game: _FakeGame) -> EALLMSelfAdaptiveMethod:
    config = EALLMSelfAdaptiveConfig(
        max_generations=3, candidates_per_hypothesis=3, initial_categories=1, starter_words_per_category=2,
        mutations_per_generation=1, max_active_hypotheses=5, trace_dir="traces", run_label="test",
        self_report=True, rationale_inheritance=False, sigma_mode="frozen_uniform", random_seed=0,
        calibration_feedback=mode,
    )
    method = EALLMSelfAdaptiveMethod(game, llm, Logger(), config)
    parent = Hypothesis(category_name="time", description="spans of time", words_tried={"span": 900})
    method.hypotheses = [parent]
    return method


def _reply(words: list[str], chance: float, bucket: str = "top100", reason: str = "because") -> dict:
    return {"name": "child", "description": "d", "words": words, "basis_words": ["span"],
            "reason": reason, "predicted_bucket": bucket, "predicted_closeness": chance}


class SelfAdaptiveLiveRecordTests(unittest.TestCase):
    def test_record_fills_from_graded_children_and_feeds_the_next_prompt(self) -> None:
        game = _FakeGame({"span": 900, "stage": 1742, "period": 57, "era": 12})
        # Second generation has two active parents (the seed and the first child), so three replies.
        llm = _FakeLLM([_reply(["stage", "period"], 0.6), _reply(["era", "zzq"], 0.9, "top10"), _reply(["span"], 0.2)])
        method = _self_adaptive("events", llm, game)

        method._mutate()  # generation with an empty record: no block yet
        first_prompt = llm.prompts[0]
        self.assertNotIn("Your record so far", first_prompt)
        self.assertEqual(len(method.calibration_record), 1)
        entry = method.calibration_record[0]
        self.assertEqual((entry.word, entry.rank, entry.stated_chance), ("period", 57, 0.6))
        sampled = [e for e in method.logger.trace if e["event"] == "OPERATOR_SAMPLED"]
        self.assertEqual(sampled[0]["details"]["calibration_feedback"]["n_graded"], 0)

        method._mutate()  # second generation: the block reports the first child
        second_prompt = llm.prompts[1]
        self.assertIn("1 earlier proposal of yours was graded", second_prompt)
        self.assertIn('"period" you stated 60%, rank 57', second_prompt)
        self.assertLess(second_prompt.index("Your record so far"), second_prompt.index(SELF_REPORT_BLOCK))
        self.assertTrue(second_prompt.endswith(SELF_REPORT_BLOCK))  # _mutate ran the prompt guard itself
        sampled = [e for e in method.logger.trace if e["event"] == "OPERATOR_SAMPLED"]
        self.assertEqual(sampled[1]["details"]["calibration_feedback"]["mode"], "events")
        self.assertEqual(sampled[1]["details"]["calibration_feedback"]["n_graded"], 1)
        # The third call (second parent of that generation) already sees the second child graded.
        self.assertIn("2 earlier proposals of yours were graded", llm.prompts[2])
        self.assertIn('"era" you stated 90%, rank 12', llm.prompts[2])
        self.assertEqual(len(method.calibration_record), 3)  # era graded (zzq invalid), span re-graded

    def test_off_leaves_prompts_and_logs_unchanged(self) -> None:
        game = _FakeGame({"span": 900, "stage": 1742, "period": 57, "era": 12})
        llm = _FakeLLM([_reply(["stage", "period"], 0.6), _reply(["era"], 0.9), _reply(["span"], 0.2)])
        method = _self_adaptive("off", llm, game)
        method._mutate()
        method._mutate()
        self.assertEqual(method.calibration_record, [])
        for prompt in llm.prompts:
            self.assertNotIn("Your record so far", prompt)
        for event in method.logger.trace:
            self.assertNotIn("calibration_feedback", event.get("details", {}))


class _FakeGuessLLM(LLMClient):
    def __init__(self, replies: list[dict]) -> None:
        super().__init__(provider="ollama", api_key="ollama", model="test-model")
        self.replies = list(replies)
        self.prompts: list[str] = []

    def _json_request_with_retry_and_raw(self, prompt: str):  # type: ignore[override]
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        return reply, json.dumps(reply)


class DirectLiveRecordTests(unittest.TestCase):
    def test_guess_prompts_carry_the_record_after_the_first_graded_guess(self) -> None:
        game = _FakeGame({"stage": 1742, "period": 57, "era": 1})
        replies = [
            {"word": "stage", "basis_words": [], "reason": "r1", "predicted_bucket": "top500", "predicted_closeness": 0.4},
            {"word": "period", "basis_words": [], "reason": "r2", "predicted_bucket": "top100", "predicted_closeness": 0.6},
            {"word": "era", "basis_words": [], "reason": "r3", "predicted_bucket": "top10", "predicted_closeness": 0.9},
        ]
        llm = _FakeGuessLLM(replies)
        config = LLMOnlyConfig(max_generations=10, trace_dir="traces", run_label="test",
                               self_report=True, calibration_feedback="summary")
        method = LLMOnlyMethod(game, llm, Logger(), config)
        method._save_trace = lambda: "unused"  # type: ignore[method-assign]
        result = method.solve()
        self.assertTrue(result["solved"])
        self.assertNotIn("Your record so far", llm.prompts[0])
        self.assertIn("1 earlier proposal of yours was graded", llm.prompts[1])
        self.assertIn("2 earlier proposals of yours were graded", llm.prompts[2])
        self.assertIn("stated on average a 50% chance", llm.prompts[2])
        self.assertIn("and 50% of those best words actually were", llm.prompts[2])
        guesses = [e for e in method.logger.trace if e["event"] == "GUESS"]
        self.assertEqual(guesses[1]["details"]["calibration_feedback"]["n_graded"], 1)
        self.assertEqual(len(method.calibration_record), 3)


if __name__ == "__main__":
    unittest.main()
