from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)
from nexamind_context_aware_engine import (
    NexaMindContextAwareEngine
)


def run_tests():
    neural = NexaMindNeuralConversationEngine()
    engine = NexaMindContextAwareEngine(neural)

    result = engine.process("চা নাকি কফি?")
    assert isinstance(result, str)
    assert result.strip()
    print("PASS: Decision Request")

    status = engine.decision_conversation.get_status()
    assert status["waiting_for_details"] is True
    print("PASS: Waiting For Details")

    result = engine.process("চা ভালো, কফি বেশি খরচ")
    assert isinstance(result, str)
    print("PASS: Follow-up Handling")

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

    decision = engine.process_decision(
        "তথ্য",
        options
    )

    assert decision["success"] is True
    assert decision["ready"] is True
    print("PASS: Decision Processing")

    assert engine.last_decision_conversation_result is not None
    print("PASS: Result Tracking")

    engine.clear_history()

    status = engine.decision_conversation.get_status()
    assert status["waiting_for_details"] is False
    print("PASS: Clear Conversation")

    assert engine.last_decision_conversation_result is None
    print("PASS: Clear Result State")

    memory_result = engine.remember(
        "test",
        "NexaMind integration test"
    )
    assert memory_result is not False
    print("PASS: Memory Integration")

    print("=== ALL 8 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
