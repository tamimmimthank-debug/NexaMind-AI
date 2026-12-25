from nexamind_reasoning_engine import NexaMindReasoningEngine


def run_test(name, condition):
    if not condition:
        raise AssertionError(f"FAIL: {name}")
    print(f"PASS: {name}")


def main():
    print("=== NexaMind Reasoning Engine Tests ===")

    engine = NexaMindReasoningEngine()

    result = engine.analyze("দুটি বিষয়ের মধ্যে তুলনা করো")
    run_test("Comparison Detection", result["reasoning_type"] == "comparison")

    result = engine.analyze("এটি কেন ঘটেছে?")
    run_test("Cause Effect Detection", result["reasoning_type"] == "cause_effect")

    result = engine.analyze("একটি পরিকল্পনা তৈরি করো")
    run_test("Planning Detection", result["reasoning_type"] == "planning")

    result = engine.analyze("বিষয়টি ব্যাখ্যা করো")
    run_test("Explanation Detection", result["reasoning_type"] == "explanation")

    result = engine.analyze("এই হিসাবটি করো")
    run_test("Calculation Detection", result["reasoning_type"] == "calculation")

    result = engine.analyze("আজকের আবহাওয়া")
    run_test("General Detection", result["reasoning_type"] == "general")

    result = engine.analyze("")
    run_test("Empty Message", result["success"] is False)

    result = engine.analyze("কীভাবে কাজ করে?")
    run_test("Successful Analysis", result["success"] is True)

    run_test("Reasoning Steps", len(result["steps"]) >= 3)

    status = engine.get_status()
    run_test("Analysis Counter", status["total_analyses"] == 7)

    run_test("Last Result", status["has_last_result"] is True)

    run_test("Reset", engine.reset() is True)
    run_test("Reset Counter", engine.get_status()["total_analyses"] == 0)

    print("=== ALL REASONING ENGINE TESTS PASSED ===")


if __name__ == "__main__":
    main()
