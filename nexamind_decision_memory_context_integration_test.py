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
from nexamind_context_aware_engine_test import run_tests


def run_integration_tests():
    print("\n=== Decision Memory Context Integration ===")

    torch.manual_seed(42)

    tokenizer = NexaMindTokenizer()
    tokenizer.train([
        "আমি NexaMind তৈরি করছি।",
        "তোমার নাম কী?",
        "আমি ভালো আছি।",
        "তুমি কী করতে পারো?",
        "বাংলাদেশের রাজধানী ঢাকা।",
        "Python নাকি Java?"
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
        decision_file = Path(temp_dir) / "decision_memory.json"

        neural_engine = NexaMindNeuralConversationEngine(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=3,
            temperature=1.0,
            top_k=5,
            memory_file=memory_file
        )

        engine = NexaMindContextAwareEngine(
            neural_engine,
            decision_memory_path=str(decision_file)
        )

        first = engine.process("Python নাকি Java?")
        assert isinstance(first, str)
        assert engine.decision_conversation.get_status()[
            "waiting_for_details"
        ]
        print("PASS: Decision Request Routing")

        options = [
            {
                "name": "Python",
                "advantages": [
                    "সহজে শেখা যায়",
                    "AI কাজে ব্যবহার হয়"
                ],
                "disadvantages": ["কিছু কাজে ধীর"]
            },
            {
                "name": "Java",
                "advantages": ["বড় সফটওয়্যারে ব্যবহার হয়"],
                "disadvantages": ["শেখা তুলনামূলক কঠিন"]
            }
        ]

        result = engine.process_decision(
            "তথ্য দিলাম",
            evaluated_options=options
        )

        assert result.get("success") is True, result
        assert result.get("ready") is True, result
        print("PASS: Decision Processing")

        assert result.get("memory_saved") is True, result
        print("PASS: Automatic Decision Memory Save")

        latest = engine.get_latest_decision()
        assert latest is not None
        assert latest["decision"] == "Python"
        print("PASS: Latest Decision Recall")

        recalled = engine.recall_decisions("Python")
        assert len(recalled) == 1
        print("PASS: Keyword Decision Recall")

        status = engine.decision_memory_status()
        assert status["memory"]["total_decisions"] == 1
        print("PASS: Decision Memory Status")

        engine.clear_history()

        assert not engine.decision_conversation.get_status()[
            "waiting_for_details"
        ]
        print("PASS: Clear Conversation State")

        assert engine.get_latest_decision() is not None
        assert engine.decision_memory_status()[
            "memory"
        ]["total_decisions"] == 1
        print("PASS: Permanent Decision Memory Preserved")

    print("\n=== ৮/৮ INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    print("=== Existing Context Engine Regression Test ===")
    run_tests()
    run_integration_tests()
