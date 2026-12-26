from nexamind_decision_experience_learning_engine import (
    NexaMindDecisionExperienceLearningEngine
)


def run_tests():
    engine = NexaMindDecisionExperienceLearningEngine()
    passed = 0

    lessons = [
        {
            "question": "কোন ব্যবসা শুরু করব",
            "decision": "অনলাইন ব্যবসা",
            "outcome": "successful",
            "lesson": "ভালো ফলাফল"
        },
        {
            "question": "কোন ব্যবসা শুরু করব",
            "decision": "অনলাইন ব্যবসা",
            "outcome": "successful",
            "lesson": "ভালো ফলাফল"
        },
        {
            "question": "কোন ব্যবসা শুরু করব",
            "decision": "দোকান ব্যবসা",
            "outcome": "unsuccessful",
            "lesson": "খারাপ ফলাফল"
        },
        {
            "question": "কোন ব্যবসা শুরু করব",
            "decision": "দোকান ব্যবসা",
            "outcome": "unsuccessful",
            "lesson": "খারাপ ফলাফল"
        }
    ]

    options = [
        {"name": "অনলাইন ব্যবসা"},
        {"name": "দোকান ব্যবসা"}
    ]

    result = engine.analyze(
        "কোন ব্যবসা শুরু করব",
        options,
        lessons
    )

    assert result["success"] is True
    passed += 1
    print("PASS: Experience Analysis")

    assert result["experience_available"] is True
    passed += 1
    print("PASS: Historical Evidence Detection")

    assert result["recommendation"] == "অনলাইন ব্যবসা"
    passed += 1
    print("PASS: Successful Experience Ranking")

    assert result["options"][0]["successful"] == 2
    passed += 1
    print("PASS: Successful Experience Count")

    assert result["options"][1]["unsuccessful"] == 2
    passed += 1
    print("PASS: Unsuccessful Experience Count")

    empty_result = engine.analyze(
        "নতুন বিষয়",
        options,
        []
    )

    assert empty_result["experience_available"] is False
    assert empty_result["recommendation"] is None
    passed += 1
    print("PASS: No Evidence Safety")

    assert engine.get_status()["total_analyses"] == 2
    passed += 1
    print("PASS: Analysis Status")

    assert engine.get_summary()["success"] is True
    passed += 1
    print("PASS: Summary Retrieval")

    assert engine.reset() is True
    assert engine.get_status()["total_analyses"] == 0
    passed += 1
    print("PASS: Engine Reset")

    print(
        f"\n=== {passed}/9 EXPERIENCE LEARNING TESTS PASSED ==="
    )


if __name__ == "__main__":
    run_tests()
