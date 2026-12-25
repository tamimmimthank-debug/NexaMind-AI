from nexamind_decision_conversation_engine import (
    NexaMindDecisionConversationEngine
)


def run_tests():
    engine = NexaMindDecisionConversationEngine()

    result = engine.process("চা নাকি কফি?")
    assert result["success"] is True
    assert result["ready"] is False
    print("PASS: Decision Conversation Start")

    assert result["stage"] == "waiting_for_details"
    print("PASS: Waiting For Details")

    assert result["options"] == ["চা", "কফি"]
    print("PASS: Options Stored")

    result = engine.process("আরও তথ্য দাও")
    assert result["success"] is True
    assert result["stage"] == "waiting_for_details"
    print("PASS: Follow-up While Waiting")

    options = [
        {
            "name": "চা",
            "advantages": ["কম খরচ", "সহজলভ্য"],
            "disadvantages": []
        },
        {
            "name": "কফি",
            "advantages": ["সুস্বাদু"],
            "disadvantages": ["বেশি খরচ"]
        }
    ]

    result = engine.process("তথ্য", options)
    assert result["success"] is True
    assert result["ready"] is True
    print("PASS: Decision Completion")

    status = engine.get_status()
    assert status["waiting_for_details"] is False
    print("PASS: Pending State Cleared")

    assert status["total_conversations"] == 1
    print("PASS: Conversation Counter")

    result = engine.process("")
    assert result["success"] is False
    print("PASS: Empty Message")

    result = engine.process("চা নাকি কফি?")
    assert result["success"] is True
    print("PASS: New Conversation")

    assert engine.reset() is True
    status = engine.get_status()
    assert status["waiting_for_details"] is False
    assert status["total_conversations"] == 0
    print("PASS: Reset")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
