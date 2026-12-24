import tempfile
from pathlib import Path
from unittest.mock import Mock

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
    print("=== Context Aware Engine Tests ===")

    torch.manual_seed(42)

    tokenizer = NexaMindTokenizer()
    tokenizer.train([
        "আমি NexaMind তৈরি করছি।",
        "তোমার নাম কী?",
        "আমি ভালো আছি।",
        "তুমি কী করতে পারো?",
        "বাংলাদেশের রাজধানী ঢাকা।"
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

        engine = NexaMindContextAwareEngine(
            neural_engine,
            max_context_messages=10
        )

        assert engine.process("") == ""
        print("PASS: Empty Message")

        engine.engine.process = Mock(return_value="পরীক্ষামূলক উত্তর")

        response = engine.process("তোমার নাম কী?")

        assert response == "পরীক্ষামূলক উত্তর"
        print("PASS: Valid Message")

        engine.engine.process.assert_called_once()

        prompt = engine.engine.process.call_args[0][0]
        assert "তোমার নাম কী?" in prompt
        print("PASS: Current Message Included")

        engine.engine.process.reset_mock()

        engine.engine.memory.context.add_message(
            "user",
            "আমার নাম তামিম"
        )

        engine.process("আমার নাম কী?")

        prompt = engine.engine.process.call_args[0][0]

        assert "আমার নাম তামিম" in prompt
        assert "আমার নাম কী?" in prompt
        print("PASS: Previous Context Included")

        assert engine.remember(
            "পরিচয়",
            "ব্যবহারকারীর নাম তামিম"
        ) is True

        assert len(engine.recall("তামিম")) == 1
        print("PASS: Memory Access")

        status = engine.memory_status()

        assert status["permanent_memories"] == 1
        print("PASS: Memory Status")

        engine.clear_history()

        assert engine.memory_status()["context_messages"] == 0
        assert engine.memory_status()["permanent_memories"] == 1
        print("PASS: Clear History")

    print("=== ALL CONTEXT AWARE TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
