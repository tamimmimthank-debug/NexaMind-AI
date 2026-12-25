import os
import tempfile

from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)


def run_tests():
    print("\n=== Decision Prediction Integration Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        memory_path = os.path.join(directory, "decisions.json")
        learning_path = os.path.join(directory, "learning.json")

        engine = NexaMindDecisionMemoryIntegration(
            memory_path=memory_path,
            learning_path=learning_path
        )

        assert engine.memory.remember(
            "Python দিয়ে AI তৈরি",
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
            "Python দিয়ে AI শেখা কার্যকর"
        )

        assert engine.record_feedback(
            2,
            "successful",
            "Python ব্যবহার করে ভালো ফল পাওয়া গেছে"
        )
        print("PASS: Learning Feedback Saved")

        patterns = engine.get_patterns()

        assert any(
            item["keyword"] == "python"
            for item in patterns
        )
        print("PASS: Learned Patterns Retrieved")

        prediction = engine.predict_outcome(
            "Python দিয়ে নতুন AI তৈরি"
        )

        assert prediction["success"]
        assert prediction["prediction_available"]
        assert prediction["prediction"] == "successful"
        print("PASS: Prediction From Learned Experience")

        status = engine.get_status()

        assert "prediction" in status
        assert status["prediction"]["total_predictions"] == 1
        print("PASS: Prediction Status Integration")

        assert engine.reset()
        assert engine.get_status()["prediction"]["total_predictions"] == 0
        print("PASS: Prediction Reset Integration")

    print("\n=== ৬/৬ INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
