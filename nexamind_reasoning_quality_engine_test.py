from nexamind_reasoning_quality_engine import (
    NexaMindReasoningQualityEngine
)


def run_test(name, condition):
    if not condition:
        raise AssertionError(f"FAIL: {name}")
    print(f"PASS: {name}")


def main():
    print("=== Reasoning Quality Engine Tests ===")

    engine = NexaMindReasoningQualityEngine()

    valid_result = {
        "success": True,
        "reasoning_type": "comparison",
        "steps": [
            "বিষয় শনাক্ত করা",
            "তথ্য বিশ্লেষণ করা",
            "সিদ্ধান্ত নেওয়া"
        ]
    }

    result = engine.evaluate(valid_result)
    run_test("Valid Reasoning", result["valid"] is True)
    run_test("Perfect Score", result["score"] == 100)
    run_test("Step Count", result["step_count"] == 3)

    result = engine.evaluate({})
    run_test("Missing Fields", result["valid"] is False)

    result = engine.evaluate(None)
    run_test("Invalid Input", result["valid"] is False)

    incomplete = {
        "success": True,
        "reasoning_type": "general",
        "steps": []
    }

    result = engine.evaluate(incomplete)
    run_test("Empty Steps Detection", result["valid"] is False)
    run_test("Empty Steps Score", result["score"] == 60)

    failed = {
        "success": False,
        "reasoning_type": "general",
        "steps": ["তথ্য বিশ্লেষণ"]
    }

    result = engine.evaluate(failed)
    run_test("Failed Reasoning Detection", result["valid"] is False)
    run_test("Failed Reasoning Score", result["score"] == 70)

    status = engine.get_status()
    run_test("Evaluation Counter", status["total_evaluations"] == 5)
    run_test("Passed Counter", status["passed_evaluations"] == 1)
    run_test("Failed Counter", status["failed_evaluations"] == 4)
    run_test("Last Result", status["has_last_result"] is True)

    run_test("Reset", engine.reset() is True)
    run_test(
        "Reset Counter",
        engine.get_status()["total_evaluations"] == 0
    )

    print("=== ALL REASONING QUALITY TESTS PASSED ===")


if __name__ == "__main__":
    main()
