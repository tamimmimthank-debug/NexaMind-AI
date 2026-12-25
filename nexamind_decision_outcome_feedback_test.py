import os
import tempfile

from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)


def run_tests():
    print("\n=== Decision Outcome Feedback Tests ===")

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
            "Python দিয়ে Machine Learning তৈরি",
            "Python",
            []
        )

        assert engine.record_feedback(
            1,
            "successful",
            "Python দিয়ে AI তৈরি সফল"
        )

        assert engine.record_feedback(
            2,
            "successful",
            "Python দিয়ে Machine Learning সফল"
        )
        print("PASS: Previous Decision Experiences Saved")

        assert engine.memory.remember(
            "Python দিয়ে নতুন AI তৈরি",
            "Python",
            []
        )
        print("PASS: New Decision Saved")

        result = engine.record_outcome(
            3,
            "successful",
            "এই সিদ্ধান্ত সফল হয়েছে"
        )

        assert result["success"]
        assert result["feedback_saved"]
        print("PASS: Outcome Feedback Recorded")

        assert result["prediction"]["success"]
        assert result["prediction"]["prediction_available"]
        print("PASS: Previous Experience Prediction")

        evaluation = result["evaluation"]

        assert evaluation["success"]
        assert evaluation["evaluated"]
        assert evaluation["correct"]
        assert evaluation["actual"] == "successful"
        print("PASS: Prediction Evaluated Correctly")

        lessons = engine.retrieve_lessons()

        assert any(
            item["decision_id"] == 3
            and item["lesson"] == "এই সিদ্ধান্ত সফল হয়েছে"
            for item in lessons
        )
        print("PASS: Outcome Lesson Persisted")

        status = engine.get_status()["quality"]

        assert status["total_evaluations"] == 1
        assert status["correct_predictions"] == 1
        print("PASS: Quality Statistics Updated")

        invalid = engine.record_outcome(
            999,
            "successful",
            "Invalid decision test"
        )

        assert not invalid["success"]
        assert invalid["reason"] == "decision_not_found"
        print("PASS: Invalid Decision Rejected")

    print("\n=== ৭/৭ OUTCOME FEEDBACK TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
