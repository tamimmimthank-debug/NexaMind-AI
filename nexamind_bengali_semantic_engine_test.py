from nexamind_bengali_semantic_engine import (
    NexaMindBengaliSemanticEngine
)


def run_tests():

    print("=== Bengali Semantic Engine Tests ===")

    engine = NexaMindBengaliSemanticEngine()

    # 1. Synonym registration
    assert engine.add_synonyms(["পানি", "জল"])
    print("PASS: Synonym Registration")

    # 2. Synonym retrieval
    synonyms = engine.get_synonyms("পানি")

    assert "জল" in synonyms
    print("PASS: Synonym Retrieval")

    # 3. Synonym matching
    assert engine.are_synonyms("পানি", "জল")
    print("PASS: Synonym Matching")

    # 4. Exact meaning matching
    result = engine.compare_meaning("বাংলা", "বাংলা")

    assert result["match_type"] == "exact"
    print("PASS: Exact Meaning Matching")

    # 5. Synonym meaning comparison
    result = engine.compare_meaning("পানি", "জল")

    assert result["related"] is True
    assert result["match_type"] == "synonym"
    print("PASS: Synonym Meaning Comparison")

    # 6. Phrase pair registration
    assert engine.add_phrase_pair(
        "আমি পানি পান করি",
        "আমি জল খাই"
    )
    print("PASS: Phrase Pair Registration")

    # 7. Phrase relation retrieval
    related = engine.get_related_phrase("আমি পানি পান করি")

    assert related == "আমি জল খাই"
    print("PASS: Phrase Relation Retrieval")

    # 8. Paraphrase matching
    result = engine.compare_meaning(
        "আমি পানি পান করি",
        "আমি জল খাই"
    )

    assert result["related"] is True
    assert result["match_type"] == "paraphrase"
    print("PASS: Paraphrase Matching")

    # 9. Empty input safety
    assert engine.are_synonyms("", "জল") is False
    assert engine.get_related_phrase("") is None
    print("PASS: Empty Input Safety")

    # 10. Statistics
    stats = engine.get_statistics()

    assert stats["synonym_groups"] == 2
    assert stats["phrase_pairs"] == 1
    print("PASS: Statistics")

    # 11. Reset
    assert engine.clear() is True
    assert engine.get_statistics()["phrase_pairs"] == 0
    print("PASS: Engine Reset")

    print("=== ALL 11 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
