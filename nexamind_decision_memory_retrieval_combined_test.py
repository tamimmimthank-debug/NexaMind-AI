import os
import tempfile

from nexamind_decision_memory_engine import (
    NexaMindDecisionMemoryEngine
)
from nexamind_decision_memory_retrieval_engine import (
    NexaMindDecisionMemoryRetrievalEngine
)
from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)
from nexamind_context_aware_engine_test import run_tests


def run_retrieval_tests():
    print("\n=== Decision Memory Retrieval Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "decisions.json")

        memory = NexaMindDecisionMemoryEngine(path)

        memory.remember(
            "Python নাকি Java?",
            "Python",
            [
                {
                    "name": "Python",
                    "advantages": ["সহজ", "AI development"],
                    "disadvantages": ["কিছু কাজে ধীর"]
                },
                {
                    "name": "Java",
                    "advantages": ["Enterprise software"],
                    "disadvantages": ["শেখা কঠিন"]
                }
            ]
        )

        memory.remember(
            "ঢাকা নাকি চট্টগ্রাম?",
            "ঢাকা",
            [
                {"name": "ঢাকা"},
                {"name": "চট্টগ্রাম"}
            ]
        )

        memory.remember(
            "চা নাকি কফি?",
            "চা",
            [
                {"name": "চা"},
                {"name": "কফি"}
            ]
        )

        retrieval = NexaMindDecisionMemoryRetrievalEngine()

        assert len(memory.recall()) == 3
        print("PASS: Memory Records Loaded")

        results = retrieval.retrieve(
            "Python AI",
            memory.recall()
        )

        assert len(results) >= 1
        assert results[0]["decision"] == "Python"
        print("PASS: Relevant Decision Retrieval")

        assert results[0]["retrieval_score"] > 0
        print("PASS: Relevance Score")

        results = retrieval.retrieve(
            "চট্টগ্রাম",
            memory.recall()
        )

        assert results[0]["decision"] == "ঢাকা"
        print("PASS: Bengali Keyword Retrieval")

        results = retrieval.retrieve(
            "চা",
            memory.recall()
        )

        assert results[0]["decision"] == "চা"
        print("PASS: Exact Topic Retrieval")

        results = retrieval.retrieve(
            "অজানা বিষয়",
            memory.recall()
        )

        assert len(results) == 0
        print("PASS: Irrelevant Query Rejection")

        results = retrieval.retrieve(
            "Python",
            memory.recall(),
            limit=1
        )

        assert len(results) <= 1
        print("PASS: Result Limit")

        assert retrieval.retrieve(
            "",
            memory.recall()
        ) == []
        print("PASS: Empty Query Rejection")

        integration = NexaMindDecisionMemoryIntegration(
            memory_path=path
        )

        results = integration.recall("Python")

        assert len(results) >= 1
        assert results[0]["decision"] == "Python"
        print("PASS: Integration Retrieval")

        status = retrieval.get_status()

        assert status["total_searches"] >= 7
        print("PASS: Retrieval Status")

    print("\n=== ১০/১০ RETRIEVAL TESTS PASSED ===")


if __name__ == "__main__":
    print("=== Existing Context Regression ===")
    run_tests()

    run_retrieval_tests()

    print("\n=== ALL TESTS COMPLETED SUCCESSFULLY ===")
