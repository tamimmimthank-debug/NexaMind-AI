from nexamind_decision_language_engine import (
    NexaMindDecisionLanguageEngine
)


def run_tests():
    print("=== Decision Language Engine Tests ===")

    engine = NexaMindDecisionLanguageEngine()

    result = engine.analyze("কোনটা ভালো হবে?")
    assert result["requires_decision"] is True
    print("PASS: Bengali Decision Detection")

    result = engine.analyze("Which is better?")
    assert result["requires_decision"] is True
    print("PASS: English Decision Detection")

    result = engine.analyze("আমাকে সিদ্ধান্ত নিতে সাহায্য করো")
    assert result["requires_decision"] is True
    print("PASS: Decision Request Detection")

    result = engine.analyze("আজ আবহাওয়া ভালো")
    assert result["requires_decision"] is False
    print("PASS: Normal Message Detection")

    result = engine.analyze("")
    assert result["success"] is False
    print("PASS: Empty Message")

    result = engine.analyze(None)
    assert result["success"] is False
    print("PASS: Invalid Input")

    assert engine.total_analyses == 4
    print("PASS: Analysis Counter")

    assert engine.last_analysis is not None
    print("PASS: Last Analysis")

    status = engine.get_status()
    assert status["total_analyses"] == 4
    print("PASS: Engine Status")

    assert engine.reset() is True
    assert engine.total_analyses == 0
    assert engine.last_analysis is None
    print("PASS: Reset")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
