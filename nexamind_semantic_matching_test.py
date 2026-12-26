
from semantic_matcher import NexaMindSemanticMatcher


def run_tests():
    print("=== NexaMind Semantic Matching Tests ===")

    matcher = NexaMindSemanticMatcher()

    # 1. Text normalization
    normalized = matcher.normalize("  আমি   বাংলা  ")

    assert normalized == "আমি বাংলা"
    print("PASS: Text Normalization")

    # 2. Identical sentence similarity
    score = matcher.similarity(
        "আমি বাংলা শিখি",
        "আমি বাংলা শিখি"
    )

    assert score == 1.0
    print("PASS: Identical Sentence Matching")

    # 3. Case-insensitive matching
    score = matcher.similarity("NexaMind AI", "nexamind ai")

    assert score == 1.0
    print("PASS: Case Insensitive Matching")

    # 4. Similar sentence comparison
    result = matcher.compare(
        "আমি বাংলা শিখি",
        "আমি বাংলা শিখি।"
    )

    assert result["similarity"] > 0.75
    assert result["is_similar"] is True
    print("PASS: Similar Sentence Comparison")

    # 5. Unrelated sentence comparison
    result = matcher.compare(
        "আমি বাংলা শিখি",
        "আজ আকাশে মেঘ আছে"
    )

    assert result["is_similar"] is False
    print("PASS: Unrelated Sentence Detection")

    # 6. Best matching candidate
    candidates = [
        "আজ বৃষ্টি হচ্ছে",
        "আমি বাংলা শিখি",
        "NexaMind একটি AI প্রকল্প"
    ]

    result = matcher.find_best_match(
        "আমি বাংলা শিখি",
        candidates
    )

    assert result is not None
    assert result["text"] == "আমি বাংলা শিখি"
    print("PASS: Best Match Retrieval")

    # 7. Threshold-based matching
    matches = matcher.find_matches(
        "আমি বাংলা শিখি",
        candidates,
        threshold=0.75
    )

    assert len(matches) >= 1
    assert matches[0]["text"] == "আমি বাংলা শিখি"
    print("PASS: Threshold Based Matching")

    # 8. Empty input safety
    assert matcher.similarity("", "আমি বাংলা") == 0.0
    assert matcher.find_best_match("", []) is None
    print("PASS: Empty Input Safety")

    print("=== ALL 8 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
