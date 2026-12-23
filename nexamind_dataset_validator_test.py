from nexamind_dataset_validator import NexaMindDatasetValidator


def run_tests():
    print("=== NexaMind Dataset Validator Tests ===")

    validator = NexaMindDatasetValidator()

    # 1. Valid Text
    result = validator.validate_text("আমি AI শিখছি")
    assert result["valid"] is True
    print("PASS: Valid Text")

    # 2. Empty Text
    result = validator.validate_text("   ")
    assert result["valid"] is False
    assert "Empty text" in result["errors"]
    print("PASS: Empty Text")

    # 3. Invalid Data Type
    result = validator.validate_text(None)
    assert result["valid"] is False
    print("PASS: Invalid Data Type")

    # 4. Text Length Limit
    result = validator.validate_text("A" * 100001)
    assert result["valid"] is False
    assert "Text is too long" in result["errors"]
    print("PASS: Text Length Limit")

    # 5. Dataset Validation
    data = ["বাংলা লেখা", "", "NexaMind AI", None]
    result = validator.validate_dataset(data)

    assert result["total"] == 4
    assert result["valid_count"] == 2
    assert result["invalid_count"] == 2
    print("PASS: Dataset Validation")

    # 6. Invalid Item Index
    indexes = [
        item["index"]
        for item in result["invalid_items"]
    ]

    assert indexes == [1, 3]
    print("PASS: Invalid Item Index")

    # 7. Statistics
    stats = validator.get_statistics(result)

    assert stats == {
        "total": 4,
        "valid": 2,
        "invalid": 2
    }
    print("PASS: Validation Statistics")

    # 8. Empty Dataset
    result = validator.validate_dataset([])

    assert result["total"] == 0
    assert result["valid_count"] == 0
    assert result["invalid_count"] == 0
    assert result["valid"] is True
    print("PASS: Empty Dataset")

    # 9. Invalid Dataset Input
    try:
        validator.validate_dataset("invalid")
        assert False
    except TypeError:
        print("PASS: Invalid Dataset Input")

    print("=== ALL VALIDATOR TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
