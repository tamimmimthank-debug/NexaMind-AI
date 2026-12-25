import os
import tempfile

from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)


def run_tests():
    print("\n=== Decision Experience Integration Tests ===")

    with tempfile.TemporaryDirectory() as directory:
        engine = NexaMindDecisionMemoryIntegration(
            memory_path=os.path.join(directory, "memory.json"),
            learning_path=os.path.join(directory, "learning.json")
        )

        assert engine.memory.remember(
            "Python দিয়ে AI তৈরি",
            "Python",
            []
        )

        assert engine.record_feedback(
            1,
            "successful",
            "Python দিয়ে AI তৈরি সফল হয়েছে"
        )
        print("PASS: Experience Data Saved")

        result = engine.analyze_experiences()

        assert result["success"]
        assert result["total_experiences"] == 1
        assert result["successful"] == 1
        assert result["success_rate"] == 100.0
        print("PASS: Experience Analysis Integration")

        summary = engine.get_experience_analysis()

        assert summary["total_experiences"] == 1
        print("PASS: Analysis Summary Retrieval")

        status = engine.get_status()

        assert "experience_analysis" in status
        assert status["experience_analysis"]["analysis_available"]
        print("PASS: Analysis Status Integration")

        assert engine.memory.remember(
            "Java দিয়ে সফটওয়্যার তৈরি",
            "Java",
            []
        )

        assert engine.record_feedback(
            2,
            "unsuccessful",
            "আরও পরীক্ষা প্রয়োজন"
        )

        updated = engine.analyze_experiences()

        assert updated["total_experiences"] == 2
        assert updated["successful"] == 1
        assert updated["unsuccessful"] == 1
        assert updated["success_rate"] == 50.0
        print("PASS: Updated Experience Analysis")

        assert engine.reset()
        reset_status = engine.get_status()

        assert not reset_status["experience_analysis"]["analysis_available"]
        print("PASS: Analysis Reset Integration")

    print("\n=== ৬/৬ EXPERIENCE INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
