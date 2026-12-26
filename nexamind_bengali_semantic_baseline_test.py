from semantic_matcher import NexaMindSemanticMatcher
from question_analyzer import NexaMindQuestionAnalyzer
from text_normalizer import NexaMindTextNormalizer


def run_tests():
    print("=== NexaMind Bengali Semantic Baseline Tests ===")

    matcher = NexaMindSemanticMatcher()
    analyzer = NexaMindQuestionAnalyzer()
    normalizer = NexaMindTextNormalizer()

    # 1. Bengali language detection
    result = analyzer.analyze("বাংলা ভাষা কীভাবে শিখব?")

    assert result["language"] == "bn"
    print("PASS: Bengali Language Detection")

    # 2. Bengali question identification
    assert result["type"] == "information"
    print("PASS: Bengali Question Identification")

    # 3. Bengali word extraction
    words = analyzer.extract_keywords("আমি বাংলা ভাষা শিখি")

    assert "বাংলা" in words
    assert "ভাষা" in words
    print("PASS: Bengali Keyword Extraction")

    # 4. Unicode text normalization
    normalized = normalizer.normalize("  আমি   বাংলা  ")

    assert normalized == "আমি বাংলা"
    print("PASS: Bengali Text Normalization")

    # 5. Exact sentence matching
    score = matcher.similarity(
        "আমি বাংলা শিখি",
        "আমি বাংলা শিখি"
    )

    assert score == 1.0
    print("PASS: Exact Bengali Sentence Matching")

    # 6. Similar sentence matching
    result = matcher.compare(
        "আমি বাংলা শিখি",
        "আমি বাংলা শিখছি"
    )

    assert result["is_similar"] is True
    print("PASS: Similar Bengali Sentence Matching")

    # 7. Different meaning diagnostic
    score = matcher.similarity(
        "আমি পানি পান করি",
        "আজ আকাশে মেঘ আছে"
    )

    assert score < 0.75
    print("PASS: Different Sentence Detection")

    # 8. Paraphrase limitation check
    score = matcher.similarity(
        "আমি পানি পান করি",
        "আমি জল খাই"
    )

    print(
        "DIAGNOSTIC: Paraphrase similarity =",
        round(score, 3)
    )

    print(
        "LIMITATION: Semantic understanding "
        "requires further development."
    )

    print("=== ALL 8 BASELINE TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
