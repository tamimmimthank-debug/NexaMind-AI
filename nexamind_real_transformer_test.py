
import tempfile
from pathlib import Path

import torch

from knowledge import NexaMindKnowledge
from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_chat_engine import NexaMindChatEngine


def run_tests():
    print("=== Real Transformer Tests ===", flush=True)

    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. Prepare real knowledge
        knowledge = NexaMindKnowledge()
        knowledge.file_path = folder / "knowledge.json"
        knowledge.knowledge = []

        assert knowledge.add(
            "NexaMind",
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
            source="test"
        )
        print("PASS: Knowledge Prepared", flush=True)

        # 2. Prepare tokenizer
        tokenizer = NexaMindTokenizer()
        tokenizer.train([
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
            "NexaMind বাংলা ভাষা বুঝতে শেখে।",
            "বাংলাদেশের রাজধানী ঢাকা।",
            "আমি বাংলা ভাষায় কথা বলি।",
            "তুমি কেমন আছো?"
        ] * 10)

        assert len(tokenizer.vocab) > 4
        print("PASS: Tokenizer Prepared", flush=True)

        # 3. Create actual Transformer
        model = NexaMindTransformer(
            vocab_size=len(tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=128,
            dropout=0.0
        )

        model.eval()
        print("PASS: Real Transformer Created", flush=True)

        # 4. Connect Chat Engine
        engine = NexaMindChatEngine(
            model,
            tokenizer,
            memory_path=str(folder / "memory.json"),
            knowledge=knowledge,
            retrieval_minimum_score=0.35
        )

        # 5. Verify actual knowledge retrieval
        context = engine._get_knowledge_context("NexaMind কী?")

        assert "NexaMind" in context
        assert "স্বাধীন Local AI প্রকল্প" in context
        print("PASS: Knowledge Retrieved", flush=True)

        # 6. Count actual Transformer forward calls
        call_count = {"value": 0}

        def count_forward_calls(module, inputs, output):
            call_count["value"] += 1

        hook = model.register_forward_hook(count_forward_calls)

        try:
            response = engine.ask(
                "NexaMind কী?",
                max_new_tokens=5
            )
        finally:
            hook.remove()

        assert call_count["value"] > 0
        print("PASS: Actual Transformer Executed", flush=True)

        # 7. Verify generated response
        assert isinstance(response, str)
        assert response.strip()
        print("PASS: Real Text Generated", flush=True)

        # 8. Verify conversation history
        assert len(engine.get_history()) == 2
        print("PASS: Conversation History", flush=True)

        print("Generated output:", repr(response), flush=True)

    print("=== ALL 8 REAL TRANSFORMER TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
