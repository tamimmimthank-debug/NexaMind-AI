from nexamind_decision_conversation_engine import (
    NexaMindDecisionConversationEngine
)


def run_tests():
    engine = NexaMindDecisionConversationEngine()

    result = engine.process("চা নাকি কফি?")
    assert result["success"] is True
    assert result["ready"] is False
    print("PASS: First Decision")

    status = engine.get_status()
    assert status["waiting_for_details"] is True
    print("PASS: Pending Decision")

    result = engine.process("আরও তথ্য চাই")
    assert result["success"] is True
    assert result["ready"] is False
    print("PASS: Incomplete Information")

    options = [
        {
            "name": "চা",
            "advantages": ["কম খরচ", "সহজলভ্য"],
            "disadvantages": []
        },
        {
            "name": "কফি",
            "advantages": ["স্বাদ ভালো"],
            "disadvantages": ["বেশি খরচ"]
        }
    ]

    result = engine.process("তথ্য", options)
    assert result["success"] is True
    assert result["ready"] is True
    print("PASS: Decision Completed")

    status = engine.get_status()
    assert status["waiting_for_details"] is False
    print("PASS: Pending State Cleared")

    result = engine.process("ঢাকা নাকি চট্টগ্রাম?")
    assert result["success"] is True
    assert result["ready"] is False
    print("PASS: Second Decision")

    status = engine.get_status()
    assert status["waiting_for_details"] is True
    print("PASS: Second Pending State")

    engine.reset()
    status = engine.get_status()
    assert status["waiting_for_details"] is False
    print("PASS: Reset")

    print("=== ALL 8 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
