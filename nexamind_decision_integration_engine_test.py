from nexamind_decision_integration_engine import (
    NexaMindDecisionIntegrationEngine
)


def run_tests():
    engine = NexaMindDecisionIntegrationEngine()

    result = engine.process("চা নাকি কফি?")
    assert result["success"] is True
    assert result["ready"] is False
    print("PASS: Option Extraction")

    assert result["options"] == ["চা", "কফি"]
    print("PASS: Extracted Option Names")

    assert result["needs_option_details"] is True
    print("PASS: Missing Details Detection")

    options = [
        {
            "name": "চা",
            "advantages": ["সহজলভ্য", "কম খরচ"],
            "disadvantages": []
        },
        {
            "name": "কফি",
            "advantages": ["সুস্বাদু"],
            "disadvantages": ["বেশি খরচ"]
        }
    ]

    result = engine.process("চা নাকি কফি?", options)
    assert result["success"] is True
    assert result["ready"] is True
    print("PASS: Decision Execution")

    result = engine.process("চা নাকি কফি?", [
        {"name": "জুস", "advantages": [], "disadvantages": []}
    ])
    assert result["success"] is False
    print("PASS: Option Name Validation")

    result = engine.process("আজ আবহাওয়া ভালো")
    assert result["success"] is False
    print("PASS: No Options Detection")

    result = engine.process("")
    assert result["success"] is False
    print("PASS: Empty Message")

    result = engine.process("চা নাকি কফি?", "invalid")
    assert result["success"] is False
    print("PASS: Invalid Option Details")

    status = engine.get_status()
    assert status["total_requests"] == 4
    print("PASS: Request Counter")

    assert status["has_last_result"] is True
    print("PASS: Engine Status")

    assert engine.reset() is True
    assert engine.total_requests == 0
    assert engine.last_result is None
    print("PASS: Reset")

    print("=== ALL 11 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
