from context_manager import NexaMindContextManager
from nexamind_intent_context_engine import NexaMindIntentContextEngine


def run_tests():
    print("=== Intent Context Engine Tests ===")

    context = NexaMindContextManager()
    engine = NexaMindIntentContextEngine(context)

    tests = [
        ("আসসালামু আলাইকুম", "greeting"),
        ("তুমি কীভাবে কাজ করো?", "question"),
        ("আমাকে সাহায্য করো", "request"),
        ("অনেক ধন্যবাদ", "gratitude"),
        ("আল্লাহ হাফেজ", "goodbye"),
        ("আজ আবহাওয়া ভালো", "general"),
        ("", "unknown"),
        (None, "unknown"),
    ]

    for message, expected in tests:
        result = engine.detect_intent(message)
        assert result == expected, (
            f"Failed: {message!r}, expected {expected}, got {result}"
        )
        print(f"PASS: Intent - {expected}")

    context.add_message("user", "বাংলাদেশের রাজধানী কী?")
    context.add_message("assistant", "বাংলাদেশের রাজধানী ঢাকা।")

    result = engine.analyze("কেন?")

    assert result["intent"] == "question"
    assert result["has_context"] is True
    assert len(result["context"]) == 2
    print("PASS: Context Analysis")

    result = engine.analyze("")

    assert result["intent"] == "unknown"
    assert result["has_context"] is False
    print("PASS: Empty Message Analysis")

    result = engine.analyze("নতুন প্রশ্ন", limit=1)

    assert len(result["context"]) == 1
    print("PASS: Context Limit")

    print("=== ALL INTENT CONTEXT TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
