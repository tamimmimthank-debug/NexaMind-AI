from context_manager import NexaMindContextManager
from nexamind_followup_engine import NexaMindFollowUpEngine


def run_tests():
    print("=== Follow-Up Engine Tests ===")

    context = NexaMindContextManager()
    engine = NexaMindFollowUpEngine(context)

    assert engine.is_follow_up("কেন?")
    print("PASS: Why Question")

    assert engine.is_follow_up("আরও বলো")
    print("PASS: More Explanation")

    assert engine.is_follow_up("সেটা কী?")
    print("PASS: Reference Question")

    assert engine.is_follow_up("উদাহরণ দাও")
    print("PASS: Example Request")

    assert not engine.is_follow_up("বাংলাদেশের রাজধানী কী?")
    print("PASS: Normal Question Detection")

    assert not engine.is_follow_up("")
    print("PASS: Empty Message")

    assert not engine.is_follow_up(None)
    print("PASS: Invalid Message")

    context.add_message("user", "বাংলাদেশের রাজধানী কী?")
    context.add_message("assistant", "বাংলাদেশের রাজধানী ঢাকা।")

    result = engine.resolve("কেন?")

    assert result["is_follow_up"] is True
    assert len(result["context"]) == 2
    assert "বাংলাদেশের রাজধানী ঢাকা" in result["resolved_message"]
    print("PASS: Previous Context Resolution")

    result = engine.resolve("নতুন একটি প্রশ্ন")

    assert result["is_follow_up"] is False
    assert result["resolved_message"] == "নতুন একটি প্রশ্ন"
    print("PASS: Normal Message Resolution")

    result = engine.resolve("")

    assert result["resolved_message"] == ""
    assert result["context"] == []
    print("PASS: Empty Message Resolution")

    print("=== ALL FOLLOW-UP TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
