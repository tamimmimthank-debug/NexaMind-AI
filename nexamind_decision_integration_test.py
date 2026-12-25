import tempfile
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)
from nexamind_context_aware_engine import (
    NexaMindContextAwareEngine
)


def run_tests():
    print("=== Decision Integration Tests ===")

    torch.manual_seed(42)

    tokenizer = NexaMindTokenizer()
    tokenizer.train([
        "আমি NexaMind তৈরি করছি।",
        "তোমার নাম কী?",
        "আমি ভালো আছি।"
    ])

    model = NexaMindTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=32,
        nhead=4,
        num_layers=1,
        max_seq_len=256,
        dropout=0.0
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        memory_file = Path(temp_dir) / "memory.json"

        neural_engine = NexaMindNeuralConversationEngine(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=3,
            temperature=1.0,
            top_k=5,
            memory_file=memory_file
        )

        engine = NexaMindContextAwareEngine(neural_engine)

        options = [
            {
                "name": "Option A",
                "advantages": ["দ্রুত", "সহজ"],
                "disadvantages": ["ব্যয়বহুল"]
            },
            {
                "name": "Option B",
                "advantages": ["সাশ্রয়ী", "নিরাপদ", "সহজ"],
                "disadvantages": []
            }
        ]

        result = engine.evaluate_decision(options)

        assert result["decision"]["success"] is True
        print("PASS: Decision Evaluation")

        assert result["decision"]["decision"] == "Option B"
        print("PASS: Best Option Selected")

        quality = result["decision_quality"]

        assert quality["success"] is True
        print("PASS: Quality Evaluation")

        assert quality["decision_valid"] is True
        print("PASS: Decision Validation")

        assert quality["quality_score"] == 75
        print("PASS: Quality Score")

        assert engine.last_decision is not None
        assert engine.last_decision_quality is not None
        print("PASS: Decision State")

        tie_result = engine.evaluate_decision([
            {
                "name": "A",
                "advantages": ["১"],
                "disadvantages": []
            },
            {
                "name": "B",
                "advantages": ["২"],
                "disadvantages": []
            }
        ])

        assert tie_result["decision"]["decision"] is None
        assert tie_result["decision_quality"]["quality"] == "uncertain"
        print("PASS: Tie Detection")

        invalid_result = engine.evaluate_decision([])

        assert invalid_result["decision"]["success"] is False
        assert invalid_result["decision_quality"]["success"] is False
        print("PASS: Invalid Options")

        assert engine.decision.total_decisions == 2
        assert engine.decision_quality.total_evaluations == 3
        print("PASS: Engine Counters")

        engine.clear_history()

        assert engine.last_decision is None
        assert engine.last_decision_quality is None
        print("PASS: Clear Decision State")

    print("=== ALL 9 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
