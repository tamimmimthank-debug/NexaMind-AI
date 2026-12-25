from nexamind_option_extractor import NexaMindOptionExtractor


def run_tests():
    engine = NexaMindOptionExtractor()

    result = engine.extract("চা নাকি কফি?")
    assert result["success"] is True
    assert len(result["options"]) == 2
    print("PASS: Bengali Naki Detection")

    result = engine.extract("Tea or Coffee?")
    assert result["success"] is True
    print("PASS: English Or Detection")

    result = engine.extract("অপশন ১: ঢাকা, অপশন ২: চট্টগ্রাম")
    assert result["success"] is True
    print("PASS: Numbered Bengali Options")

    result = engine.extract("Option 1: Apple, Option 2: Samsung")
    assert result["success"] is True
    print("PASS: Numbered English Options")

    result = engine.extract("ঢাকা বনাম চট্টগ্রাম")
    assert result["success"] is False
    print("PASS: Unsupported Separator")

    result = engine.extract("")
    assert result["success"] is False
    print("PASS: Empty Input")

    result = engine.extract(None)
    assert result["success"] is False
    print("PASS: Invalid Input")

    result = engine.extract("চা নাকি চা?")
    assert result["success"] is False
    print("PASS: Duplicate Options")

    assert engine.total_extractions == 6
    print("PASS: Extraction Counter")

    assert engine.get_status()["has_last_extraction"] is True
    print("PASS: Engine Status")

    assert engine.reset() is True
    assert engine.total_extractions == 0
    print("PASS: Reset")

    print("=== ALL 11 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
