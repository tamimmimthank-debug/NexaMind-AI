import os
import tempfile

from nexamind_decision_memory_engine import (
    NexaMindDecisionMemoryEngine
)


def run_tests():
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "decision_memory.json")
        engine = NexaMindDecisionMemoryEngine(path)

        assert engine.get_status()["total_decisions"] == 0
        print("PASS: Initial Memory")

        assert engine.remember(
            "চা নাকি কফি?",
            "চা",
            ["চা", "কফি"]
        ) is True
        print("PASS: Save Decision")

        assert engine.get_status()["total_decisions"] == 1
        print("PASS: Decision Counter")

        result = engine.recall("চা")
        assert len(result) == 1
        print("PASS: Keyword Recall")

        latest = engine.get_latest()
        assert latest["decision"] == "চা"
        print("PASS: Latest Decision")

        assert engine.remember(
            "ঢাকা নাকি চট্টগ্রাম?",
            "ঢাকা"
        ) is True
        print("PASS: Multiple Decisions")

        assert len(engine.recall()) == 2
        print("PASS: Recall All")

        new_engine = NexaMindDecisionMemoryEngine(path)
        assert len(new_engine.recall()) == 2
        print("PASS: Persistent Memory")

        assert engine.remember("", "চা") is False
        print("PASS: Reject Empty Question")

        assert engine.remember("প্রশ্ন", "") is False
        print("PASS: Reject Empty Decision")

        assert engine.clear() is True
        assert len(engine.recall()) == 0
        print("PASS: Clear Memory")

        print("=== ALL 11 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
