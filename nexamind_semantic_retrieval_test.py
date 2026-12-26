from nexamind_bengali_semantic_engine import (
    NexaMindBengaliSemanticEngine
)
from knowledge_retriever import NexaMindKnowledgeRetriever


class MockKnowledge:

    def get_all(self):
        return [
            {
                "topic": "পানি",
                "information": "পানি মানুষের জীবনের জন্য প্রয়োজনীয়।",
                "source": "test"
            },
            {
                "topic": "বাংলা ভাষা",
                "information": "বাংলা একটি ভাষা।",
                "source": "test"
            }
        ]


def run_tests():

    print("=== Semantic Retrieval Tests ===")

    semantic = NexaMindBengaliSemanticEngine()

    semantic.add_synonyms(["পানি", "জল"])

    knowledge = MockKnowledge()

    retriever = NexaMindKnowledgeRetriever(
        knowledge,
        semantic_engine=semantic
    )

    # 1. Normal retrieval
    results = retriever.search("পানি")

    assert len(results) > 0
    print("PASS: Normal Retrieval")

    # 2. Synonym retrieval
    results = retriever.search("জল")

    assert len(results) > 0
    assert results[0]["topic"] == "পানি"
    print("PASS: Synonym Retrieval")

    # 3. Best answer
    result = retriever.get_best_answer("জল")

    assert result is not None
    assert result["topic"] == "পানি"
    print("PASS: Best Answer Retrieval")

    # 4. Unknown query
    results = retriever.search(
        "মহাকাশযান",
        minimum_score=0.99
    )

    assert results == []
    print("PASS: Unknown Query Safety")

    # 5. Empty input
    assert retriever.search("") == []
    print("PASS: Empty Query Safety")

    # 6. Invalid limit
    assert retriever.search("পানি", limit=0) == []
    print("PASS: Invalid Limit Safety")

    # 7. Without semantic engine
    basic = NexaMindKnowledgeRetriever(knowledge)

    results = basic.search("পানি")

    assert len(results) > 0
    print("PASS: Backward Compatibility")

    print("=== ALL 7 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
