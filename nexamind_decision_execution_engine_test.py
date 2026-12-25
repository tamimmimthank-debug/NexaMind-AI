from nexamind_decision_execution_engine import (
    NexaMindDecisionExecutionEngine
)


def run_tests():
    engine = NexaMindDecisionExecutionEngine()

    result = engine.execute("কোনটা ভালো হবে?", [
        {"name": "Option A", "advantages": ["সহজ", "কম খরচ"], "disadvantages": []},
        {"name": "Option B", "advantages": ["দ্রুত"], "disadvantages": ["বেশি খরচ"]}
    ])
    assert result["success"] is True
    print("PASS: Valid Decision Execution")

    assert result["decision"] is not None
    print("PASS: Decision Result")

    assert result["quality"] is not None
    print("PASS: Quality Result")

    result = engine.execute("আজ আবহাওয়া ভালো", [
        {"name": "A", "advantages": ["ভালো"], "disadvantages": []},
        {"name": "B", "advantages": [], "disadvantages": ["খারাপ"]}
    ])
    assert result["success"] is False
    print("PASS: Non-Decision Request")

    result = engine.execute("কোনটা ভালো হবে?", [])
    assert result["success"] is False
    print("PASS: Missing Options")

    result = engine.execute("কোনটা ভালো হবে?", [
        {"name": "A", "advantages": [], "disadvantages": []}
    ])
    assert result["success"] is False
    print("PASS: Insufficient Options")

    result = engine.execute("", [])
    assert result["success"] is False
    print("PASS: Empty Message")

    result = engine.execute(None, [])
    assert result["success"] is False
    print("PASS: Invalid Message")

    assert engine.total_executions == 1
    print("PASS: Execution Counter")

    status = engine.get_status()
    assert status["has_last_execution"] is True
    print("PASS: Engine Status")

    assert engine.reset() is True
    assert engine.total_executions == 0
    assert engine.last_execution is None
    print("PASS: Reset")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
