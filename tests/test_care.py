"""Regression tests using the saved models, policy store and local CPU embedder."""
import unittest

from src.agent import policy_query, run_agent
from src.agent_experiments import SCENARIOS, SCRIPT
from src.llm import NO_ANSWER
from src.memory import Memory
from src.order_ids import parse_order_ids
from src.rag import answer, expand_query
from src.rag_experiments import QUESTIONS, OUT_OF_SCOPE
from src.tools import get_order_details


class OrderTests(unittest.TestCase):
    def test_references(self):
        self.assertEqual(parse_order_ids("My order #ord000266?"), (["ORD000266"], []))
        self.assertEqual(parse_order_ids("I ordered two ordinary meals, both orders arrived."), ([], []))
        for oid in ("ORD00026", "ORD12ABC", "ORDAB1234", "ORD1234567", "ORD000266X",
                    "ORD-123456", "ORD 123456", "ORD123-456", "ORD１２３４５６", "ORD"):
            with self.subTest(oid=oid):
                result = run_agent(f"Where is {oid}?")
                self.assertEqual(result["rule"], "R2")
                self.assertEqual(result["tools_called"], [])
                self.assertIn("error", get_order_details(oid))

    def test_rejected_message_cannot_replace_remembered_order(self):
        memory = Memory()
        run_agent("My order ORD000266 was late.", memory)
        for message in ("   ", "ORD000001 and ORD12ABC", "ORD000001-XX"):
            self.assertEqual(run_agent(message, memory)["tools_called"], [])
        self.assertIn("ORD000266", run_agent("Any compensation?", memory)["answer"])

    def test_scenarios(self):
        for message, expected in SCENARIOS:
            with self.subTest(message=message):
                result = run_agent(message)
                if "tools" in expected:
                    self.assertEqual(result["tools_called"], expected["tools"])
                if "delay" in expected:
                    self.assertEqual(result["tools_called"][:2], ["get_order_details", "check_delay_compensation"])
                    comp = result["trace"][1]["observation"]
                    self.assertEqual(comp["delay_min"], expected["delay"])
                    self.assertEqual(comp["compensation_inr"], expected["inr"])
                if "policy" in expected:
                    self.assertTrue(result["answer"].endswith(f"[{expected['policy']}]"))
                if expected.get("refuse"):
                    self.assertIn("Sorry", result["answer"])

    def test_conversation(self):
        memory = Memory()
        turns = [run_agent(message, memory) for message in SCRIPT]
        self.assertIn("104 minutes", turns[2]["answer"])
        self.assertIn("INR 100", turns[2]["answer"])
        for fact in ("ORD000266", "Aarav", "[MEMORY]"):
            self.assertIn(fact, turns[10]["answer"])
        self.assertEqual(turns[11]["recalled"][0]["turn"], 6)
        self.assertIn(SCRIPT[5], turns[11]["answer"])
        self.assertTrue(turns[10]["buffer"]["older_turns_dropped"])
        self.assertTrue(all(t["buffer"]["view_tokens"] <= 150 for t in turns))


class PolicyTests(unittest.TestCase):
    def test_category_changes_search_only_with_evidence(self):
        text = "How long does a card refund take?"
        p = dict(text=text, category="refund_status", category_confidence=0.95)
        self.assertIn("refund timelines", policy_query(p))
        self.assertEqual(policy_query(dict(p, category="payment_failure")), text)
        self.assertEqual(policy_query(dict(p, category_confidence=0.45)), text)
        self.assertIn("refund timelines", run_agent(text)["trace"][0]["action_input"])

    def test_assignment_queries(self):
        for question, policy in QUESTIONS:
            with self.subTest(question=question):
                self.assertTrue(answer(question).endswith(f"[{policy}]"))
                self.assertTrue(run_agent(question)["answer"].endswith(f"[{policy}]"))

    def test_extra_phrasings(self):
        for text, policy in [("The rider kept me waiting for dinner", "P01"),
                             ("My pizza was burnt and cold", "P04"),
                             ("My support ticket is still open. Can I speak to a supervisor?", "P12")]:
            with self.subTest(text=text):
                self.assertTrue(answer(text).endswith(f"[{policy}]"))

    def test_unrelated_questions(self):
        for text in OUT_OF_SCOPE:
            with self.subTest(text=text):
                self.assertEqual(answer(text), NO_ANSWER)
                self.assertEqual(run_agent(text)["answer"], NO_ANSWER)
        for text in ("Why is winter cold?", "The train was late", "How long should I wait?"):
            self.assertEqual(expand_query(text), text)


if __name__ == "__main__":
    unittest.main()
