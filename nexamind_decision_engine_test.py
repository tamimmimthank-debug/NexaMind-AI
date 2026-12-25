from nexamind_decision_engine import NexaMindDecisionEngine


def run_test(name, condition):
    if not condition:
        raise AssertionError(f"FAIL: {name}")
    print(f"PASS: {name}")


def main():
    print("=== NexaMind Decision Engine Tests ===")

    engine = NexaMindDecisionEngine()

    options = [
        {
            "name": "Option A",
            "advantages": ["সহজ", "দ্রুত", "কম খরচ"],
            "disadvantages": ["সীমিত সুবিধা"]
        },
        {
            "name": "Option B",
            "advantages": ["বেশি সুবিধা", "নির্ভরযোগ্য"],
            "disadvantages": []
        }
    ]

    result = engine.evaluate_options(options)

    run_test("Valid Options", result["success"] is True)
    run_test("Best Decision", result["decision"] == "Option B")
    run_test("Option Count", len(result["options"]) == 2)
    run_test("Confidence", result["confidence"] == "basic")

    result = engine.evaluate_options([])
    run_test("Empty Options", result["success"] is False)

    result = engine.evaluate_options(["invalid", None])
    run_test("Invalid Options", result["success"] is False)

    tied_options = [
        {
            "name": "A",
            "advantages": ["ভালো"],
            "disadvantages": []
        },
        {
            "name": "B",
            "advantages": ["ভালো"],
            "disadvantages": []
        }
    ]

    result = engine.evaluate_options(tied_options)
    run_test("Equal Score Detection", result["decision"] is None)
    run_test("Low Confidence", result["confidence"] == "low")

    result = engine.compare(
        {"name": "A", "advantages": ["দ্রুত"], "disadvantages": []},
        {"name": "B", "advantages": [], "disadvantages": ["ধীর"]}
    )
    run_test("Compare Options", result["success"] is True)

    status = engine.get_status()
    run_test("Decision Counter", status["total_decisions"] == 3)
    run_test("Last Decision", status["has_last_decision"] is True)

    run_test("Reset", engine.reset() is True)
    run_test(
        "Reset Counter",
        engine.get_status()["total_decisions"] == 0
    )

    print("=== ALL DECISION ENGINE TESTS PASSED ===")


if __name__ == "__main__":
    main()
