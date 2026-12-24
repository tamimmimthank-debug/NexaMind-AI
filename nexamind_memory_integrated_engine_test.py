import tempfile
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)


def run_tests():
    print("=== Memory Integrated Engine Tests ===")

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
        max_seq_len=128,
        dropout=0.0
    )

    with tempfile.TemporaryDirectory() as temp_dir:
        memory_file = Path(temp_dir) / "test_memory.json"

        engine = NexaMindNeuralConversationEngine(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=3,
            temperature=1.0,
            top_k=5,
            memory_file=memory_file
        )

        assert engine.remember(
            "পরিচয়",
            "ব্যবহারকারীর নাম তামিম"
        ) is True
        print("PASS: Save Permanent Memory")

        memories = engine.recall("তামিম")

        assert len(memories) == 1
        assert memories[0]["information"] == "ব্যবহারকারীর নাম তামিম"
        print("PASS: Recall Memory")

        assert engine.remember("", "") is False
        print("PASS: Reject Empty Memory")

        response = engine.process("আমি কে?")

        assert isinstance(response, str)
        assert response.strip()
        print("PASS: Memory Integrated Response")

        status = engine.memory_status()

        assert status["context_messages"] == 2
        assert status["permanent_memories"] == 1
        print("PASS: Memory Status")

        context = engine.memory.build_context()

        assert "আমি কে?" in context
        assert "NexaMind:" in context
        print("PASS: Conversation Context")

        engine.clear_history()

        assert engine.message_count() == 0
        assert engine.memory_status()["context_messages"] == 0
        assert engine.memory_status()["permanent_memories"] == 1
        print("PASS: Clear History Keeps Permanent Memory")

        new_engine = NexaMindNeuralConversationEngine(
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=3,
            temperature=1.0,
            top_k=5,
            memory_file=memory_file
        )

        saved = new_engine.recall("তামিম")

        assert len(saved) == 1
        assert saved[0]["information"] == "ব্যবহারকারীর নাম তামিম"
        print("PASS: Memory Persistence After Reload")

    print("=== ALL MEMORY INTEGRATION TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
