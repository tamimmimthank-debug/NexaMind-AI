
import tempfile
from pathlib import Path

import torch

from knowledge import NexaMindKnowledge
from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_chat_engine import NexaMindChatEngine


def run_tests():
    print("=== Real Knowledge Chat Tests ===", flush=True)

    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        # 1. Create and save real knowledge
        knowledge = NexaMindKnowledge()
        knowledge.file_path = folder / "knowledge.json"
        knowledge.knowledge = []

        assert knowledge.add(
            "NexaMind",
            "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
            source="local_test"
        )
        print("PASS: Real Knowledge Saved", flush=True)

        # 2. Load knowledge in a fresh instance
        loaded_knowledge = NexaMindKnowledge()
        loaded_knowledge.file_path = folder / "knowledge.json"
        loaded_knowledge.knowledge = loaded_knowledge.load()

        assert loaded_knowledge.count() == 1
        print("PASS: Real Knowledge Reloaded", flush=True)

        # 3. Prepare tokenizer and model
        tokenizer = NexaMindTokenizer()
        tokenizer.train([
            "NexaMind একটি Local AI প্রকল্প।",
            "আমি বাংলা শিখছি।",
            "তুমি কেমন আছো?"
        ] * 10)

        model = NexaMindTransformer(
            vocab_size=len(tokenizer.vocab),
            d_model=32,
            nhead=4,
            num_layers=2,
            max_seq_len=64,
            dropout=0.0
        )

        # 4. Connect actual loaded knowledge to chat
        engine = NexaMindChatEngine(
            model,
            tokenizer,
            memory_path=str(folder / "chat_memory.json"),
            knowledge=loaded_knowledge,
            retrieval_minimum_score=0.35
        )

        captured = {}

        def fake_generate(prompt, max_new_tokens=40):
            captured["prompt"] = prompt
            return "NexaMind একটি স্বাধীন Local AI প্রকল্প।"

        engine.generator.generate = fake_generate

        # 5. Ask a question
        response = engine.ask(
            "NexaMind কী?",
            max_new_tokens=3
        )

        assert response == "NexaMind একটি স্বাধীন Local AI প্রকল্প।"
        print("PASS: Chat Response", flush=True)

        # 6. Verify actual saved knowledge reached the prompt
        prompt = captured["prompt"]

        assert "Relevant knowledge:" in prompt
        assert "NexaMind" in prompt
        assert "স্বাধীন Local AI প্রকল্প" in prompt
        print("PASS: Real Knowledge Reached Chat Prompt", flush=True)

        # 7. Verify conversation history
        assert len(engine.get_history()) == 2
        print("PASS: Conversation History", flush=True)

    print("=== ALL 7 REAL KNOWLEDGE CHAT TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
