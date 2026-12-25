import os
import tempfile

from nexamind_decision_memory_engine import (
    NexaMindDecisionMemoryEngine
)
from nexamind_decision_learning_engine import (
    NexaMindDecisionLearningEngine
)
from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)
from nexamind_decision_memory_retrieval_combined_test import (
    run_retrieval_tests
)
from nexamind_context_aware_engine_test import run_tests


def run_learning_tests():
    print("\n=== Decision Memory Learning Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        memory_path = os.path.join(directory, "decisions.json")
        learning_path = os.path.join(directory, "learning.json")

        memory = NexaMindDecisionMemoryEngine(memory_path)

        assert memory.remember(
            "Python নাকি Java?",
            "Python",
            [{"name": "Python"}, {"name": "Java"}]
        )
        print("PASS: Decision Memory Setup")

        learning = NexaMindDecisionLearningEngine(learning_path)

        assert learning.learn(
            1,
            "Python নাকি Java?",
            "Python",
            "successful",
            "Python দিয়ে AI শেখা শুরু করা কার্যকর হয়েছে।"
        )
        print("PASS: Save Confirmed Learning")

        assert len(learning.recall()) == 1
        print("PASS: Recall Learning")

        results = learning.recall("Python")
        assert len(results) == 1
        print("PASS: Keyword Learning Search")

        assert learning.learn(
            2,
            "অন্য সিদ্ধান্ত",
            "Option A",
            "invalid",
            "পরীক্ষামূলক শিক্ষা"
        ) is False
        print("PASS: Reject Invalid Outcome")

        assert learning.learn(
            1,
            "Python নাকি Java?",
            "Python",
            "successful",
            ""
        ) is False
        print("PASS: Reject Empty Lesson")

        assert learning.learn(
            999,
            "প্রশ্ন",
            "উত্তর",
            "neutral",
            "পরীক্ষা"
        )
        print("PASS: Independent Learning Record")

        reloaded = NexaMindDecisionLearningEngine(learning_path)
        assert len(reloaded.recall()) == 2
        print("PASS: Persistent Learning")

        status = reloaded.get_status()
        assert status["total_lessons"] == 2
        print("PASS: Learning Status")

        assert reloaded.clear()
        assert len(reloaded.recall()) == 0
        print("PASS: Clear Learning")

    print("\n=== ৯/৯ LEARNING TESTS PASSED ===")


def run_integration_learning_tests():
    print("\n=== Learning Integration Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        memory_path = os.path.join(directory, "decisions.json")
        learning_path = os.path.join(directory, "learning.json")

        engine = NexaMindDecisionMemoryIntegration(
            memory_path=memory_path,
            learning_path=learning_path
        )

        assert engine.memory.remember(
            "Python নাকি Java?",
            "Python",
            [{"name": "Python"}, {"name": "Java"}]
        )
        print("PASS: Integration Memory Setup")

        assert engine.record_feedback(
            1,
            "successful",
            "Python দিয়ে AI শেখা শুরু করা কার্যকর হয়েছে।"
        )
        print("PASS: Record Decision Feedback")

        lessons = engine.retrieve_lessons("Python")
        assert len(lessons) == 1
        print("PASS: Retrieve Learned Lesson")

        assert engine.record_feedback(
            999,
            "successful",
            "অজানা সিদ্ধান্ত"
        ) is False
        print("PASS: Reject Unknown Decision")

        status = engine.get_status()
        assert status["learning"]["total_lessons"] == 1
        print("PASS: Integrated Learning Status")

    print("\n=== ৫/৫ INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    print("=== Existing Context Regression ===")
    run_tests()

    print("\n=== Existing Retrieval Regression ===")
    run_retrieval_tests()

    run_learning_tests()
    run_integration_learning_tests()

    print("\n=== ALL TESTS COMPLETED SUCCESSFULLY ===")
