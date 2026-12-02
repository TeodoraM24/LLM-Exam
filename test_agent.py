"""Offline tests for the agent loop. A scripted fake model replaces Ollama,
so these run instantly and prove the control flow (tools, guardrail, reviewer,
step limit, car tool) independent of model quality.
Run: python -m unittest test_agent -v
"""

import unittest
from unittest import mock

import agent
import config


class FakeIndex:
    records = [{"source": "rag_basics.md"}, {"source": "ml_concepts.md"}]

    def retrieve(self, query, k):
        return [{"source": "rag_basics.md", "chunk_id": 0, "text": "Cosine similarity compares angles.",
                 "score": 0.9}]


class FakeCarIndex:
    """Stands in for the training-rows-only index; remembers the last query."""
    records = []
    last_query = None

    def retrieve(self, query, k):
        FakeCarIndex.last_query = query
        return [{"source": "train.csv", "chunk_id": 3,
                 "text": "cylinders: 4, displacement: 97 cu in, horsepower: 88 hp, weight: 2130 lb, "
                         "acceleration: 14.5 s (0-60 mph), model year: 70 -> mpg: 27",
                 "score": 0.8}]


def tool_call(query="cosine similarity"):
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "search_notes", "arguments": {"query": query}}}]}


def car_call(**overrides):
    args = {"cylinders": 4, "displacement": 98, "horsepower": 80, "weight": 2200,
            "acceleration": 15, "model_year": 76}
    args.update(overrides)
    args = {k: v for k, v in args.items() if v is not None}
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": "estimate_mpg", "arguments": args}}]}


def final(text):
    return {"role": "assistant", "content": text}


def run(model_replies, reviewer_replies, car_index=None):
    """Returns (agent output, list of tool-name lists offered on each model call)."""
    with mock.patch("rag.chat_with_tools", side_effect=model_replies) as chat_mock, \
         mock.patch("rag.chat", side_effect=reviewer_replies):
        out = agent.run_agent("What is cosine similarity?", FakeIndex(), car_index)
    offered = [[t["function"]["name"] for t in c.args[1]] for c in chat_mock.call_args_list]
    return out, offered


class AgentLoopTests(unittest.TestCase):
    def test_search_then_answer_passes_review(self):
        out, _ = run([tool_call(), final("It compares angles (rag_basics.md).")], ["PASS"])
        self.assertEqual(out["review"], "PASS")
        self.assertEqual(len(out["chunks"]), 1)
        self.assertIn("tool search_notes", out["trace"][0])

    def test_guardrail_forces_a_tool_call(self):
        out, _ = run([final("From memory..."), tool_call(), final("Grounded answer.")], ["PASS"])
        self.assertTrue(any("nudged" in t for t in out["trace"]))
        self.assertEqual(out["answer"], "Grounded answer.")

    def test_reviewer_fail_triggers_one_revision(self):
        out, _ = run([tool_call(), final("Wrong claim."), final("Corrected answer.")],
                     ["FAIL: claim not in notes", "PASS"])
        self.assertEqual(out["answer"], "Corrected answer.")
        self.assertEqual(out["review"], "PASS")

    def test_revision_limit_is_respected(self):
        out, _ = run([tool_call(), final("Bad 1."), final("Bad 2.")], ["FAIL: x", "FAIL: y"])
        self.assertEqual(out["answer"], "Bad 2.")     # no third attempt
        self.assertTrue(out["review"].startswith("FAIL"))

    def test_step_limit_stops_endless_tool_loop(self):
        out, _ = run([tool_call() for _ in range(config.AGENT_MAX_STEPS)], [])
        self.assertTrue(any("AGENT_MAX_STEPS" in t for t in out["trace"]))
        self.assertTrue(out["answer"])


class CarToolTests(unittest.TestCase):
    def test_car_tool_offered_only_when_car_index_given(self):
        _, offered_without = run([tool_call(), final("x")], ["PASS"])
        self.assertNotIn("estimate_mpg", offered_without[0])
        _, offered_with = run([tool_call(), final("x")], ["PASS"], car_index=FakeCarIndex())
        self.assertIn("estimate_mpg", offered_with[0])

    def test_estimate_mpg_retrieves_training_cars(self):
        out, _ = run([car_call(), final("About 27 mpg (estimate).")], ["PASS"],
                     car_index=FakeCarIndex())
        self.assertEqual(out["chunks"][0]["source"], "train.csv")
        self.assertIn("cylinders: 4", FakeCarIndex.last_query)
        self.assertIn("model year: 76", FakeCarIndex.last_query)

    def test_four_digit_year_is_normalised(self):
        run([car_call(model_year=1976), final("About 27 mpg.")], ["PASS"], car_index=FakeCarIndex())
        self.assertIn("model year: 76", FakeCarIndex.last_query)

    def test_missing_spec_is_reported_not_guessed(self):
        FakeCarIndex.last_query = None
        out, _ = run([car_call(weight=None), final("What is the car's weight?")], [],
                     car_index=FakeCarIndex())
        self.assertIsNone(FakeCarIndex.last_query)       # no retrieval happened
        self.assertEqual(out["chunks"], [])
        self.assertEqual(out["answer"], "What is the car's weight?")
        self.assertFalse(any("nudged" in t for t in out["trace"]))  # asking the user is allowed


if __name__ == "__main__":
    unittest.main()
