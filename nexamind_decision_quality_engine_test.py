from nexamind_decision_quality_engine import NexaMindDecisionQualityEngine


def run_tests():
    engine = NexaMindDecisionQualityEngine()

    valid_data = {
        "success": True,
        "decision": "Option A",
        "options": [
            {"name": "Option A", "score": 3},
            {"name": "Option B", "score": 1}
        ]
    }

    tie_data = {
        "success": True,
        "decision": None,
        "options": [
            {"name": "Option A", "score": 2},
            {"name": "Option B", "score": 2}
        ]
    }

    tests = []

    result = engine.evaluate(valid_data)
    tests.append(("Valid Decision", result["success"] is True))

    tests.append(("Quality Score", result["quality_score"] == 75))

    tests.append(("Decision Validation", result["decision_valid"] is True))

    tests.append(("Basic Quality", result["quality"] == "basic"))

    tests.append(("Option Count", result["option_count"] == 2))

    tests.append(("Score Gap", result["score_gap"] == 2))

    result = engine.evaluate(tie_data)
    tests.append(("Tie Detection", result["quality"] == "uncertain"))

    tests.append(("Low Confidence", result["confidence"] == "low"))

    invalid = dict(valid_data)
    invalid["decision"] = "Option B"

    result = engine.evaluate(invalid)
    tests.append(("Wrong Decision Detection", result["decision_valid"] is False))

    result = engine.evaluate({})
    tests.append(("Invalid Input", result["success"] is False))

    result = engine.evaluate(None)
    tests.append(("Empty Input", result["success"] is False))

    result = engine.evaluate({
        "success": True,
        "decision": "A",
        "options": [{"name": "A", "score": "bad"}]
    })
    tests.append(("Invalid Score", result["success"] is False))

    status = engine.get_status()
    tests.append(("Evaluation Counter", status["total_evaluations"] == 6))

    tests.append(("Last Assessment", status["has_last_assessment"] is True))

    tests.append(("Reset", engine.reset() is True))

    tests.append(("Reset Counter", engine.get_status()["total_evaluations"] == 0))

    passed = 0

    print("=== NexaMind Decision Quality Engine Tests ===")

    for name, success in tests:
        if success:
            print("PASS:", name)
            passed += 1
        else:
            print("FAIL:", name)

    print(f"=== {passed}/{len(tests)} TESTS PASSED ===")

    if passed == len(tests):
        print("=== ALL TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
