import os
import tempfile

from nexamind_decision_pattern_learning_engine import (
    NexaMindDecisionPatternLearningEngine
)
from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)
from nexamind_decision_memory_retrieval_combined_test import (
    run_retrieval_tests
)
from nexamind_context_aware_engine_test import run_tests


def run_pattern_tests():
    print("\n=== Decision Pattern Learning Tests ===")

    engine = NexaMindDecisionPatternLearningEngine()

    lessons = [
        {
            "question": "Python দিয়ে AI তৈরি",
            "decision": "Python নির্বাচন",
            "outcome": "successful",
            "lesson": "Python দিয়ে AI শেখা কার্যকর"
        },
        {
            "question": "Python দিয়ে Machine Learning",
            "decision": "Python ব্যবহার",
            "outcome": "successful",
            "lesson": "Python শেখা ভালো ফল দিয়েছে"
        },
        {
            "question": "Java দিয়ে Android",
            "decision": "Java নির্বাচন",
            "outcome": "unsuccessful",
            "lesson": "Java প্রকল্পে সমস্যা হয়েছে"
        }
    ]

    patterns = engine.analyze(lessons)

    assert len(patterns) > 0
    print("PASS: Pattern Detection")

    python_pattern = next(
        (item for item in patterns if item["keyword"] == "python"),
        None
    )

    assert python_pattern is not None
    print("PASS: Repeated Keyword Detection")

    assert python_pattern["frequency"] >= 2
    print("PASS: Pattern Frequency")

    assert python_pattern["outcomes"]["successful"] >= 2
    print("PASS: Outcome Pattern Analysis")

    assert engine.analyze(lessons, 4) == []
    print("PASS: Minimum Frequency Filter")

    assert engine.analyze(None) == []
    print("PASS: Invalid Input Rejection")

    assert engine.analyze(lessons, 1) == []
    print("PASS: Invalid Frequency Rejection")

    status = engine.get_status()
    assert status["total_analyses"] == 4
    print("PASS: Analysis Status")

    assert engine.reset()
    assert engine.get_status()["total_patterns"] == 0
    print("PASS: Reset Engine")

    print("\n=== ৯/৯ PATTERN TESTS PASSED ===")


def run_pattern_integration_tests():
    print("\n=== Pattern Integration Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        memory_path = os.path.join(directory, "decisions.json")
        learning_path = os.path.join(directory, "learning.json")

        engine = NexaMindDecisionMemoryIntegration(
            memory_path=memory_path,
            learning_path=learning_path
        )

        assert engine.memory.remember(
            "Python দিয়ে AI",
            "Python",
            []
        )

        assert engine.memory.remember(
            "Python দিয়ে Machine Learning",
            "Python",
            []
        )
        print("PASS: Decision Memory Setup")

        assert engine.record_feedback(
            1,
            "successful",
            "Python শেখা কার্যকর"
        )

        assert engine.record_feedback(
            2,
            "successful",
            "Python দিয়ে ভালো ফল পাওয়া গেছে"
        )
        print("PASS: Confirmed Feedback Saved")

        patterns = engine.get_patterns()

        assert any(
            item["keyword"] == "python"
            for item in patterns
        )
        print("PASS: Integrated Pattern Detection")

        status = engine.get_status()
        assert "patterns" in status
        print("PASS: Integrated Pattern Status")

    print("\n=== ৪/৪ INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    print("=== Existing Context Regression ===")
    run_tests()

    print("\n=== Existing Retrieval Regression ===")
    run_retrieval_tests()

    run_pattern_tests()
    run_pattern_integration_tests()

    print("\n=== ALL TESTS COMPLETED SUCCESSFULLY ===")
