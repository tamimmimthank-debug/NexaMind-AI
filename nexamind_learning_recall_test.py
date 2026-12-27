
import tempfile
from pathlib import Path

import torch

from knowledge import NexaMindKnowledge
from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_chat_engine import NexaMindChatEngine


def run_tests():
    print("=== Learning and Recall Tests ===", flush=True)

    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        storage = folder / "knowledge.json"

        # 1. Create knowledge storage
        knowledge = NexaMindKnowledge()
        knowledge.file_path = storage
        knowledge.knowledge = []

        # 2. Teach NexaMind a new fact
        assert knowledge.add(
            "বাংলাদেশের রাজধানী",
            "বাংলাদেশের রাজধানী ঢাকা।",
            source="user_learning"
        )
        print("PASS: New Information Learned", flush=True)

        # 3. Reload learned information
        reloaded = NexaMindKnowledge()
        reloaded.file_path = storage
        reloaded.knowledge = reloaded.load()

        assert reloaded.count() == 1
        print("PASS: Learned Information Persisted", flush=True)

        # 4. Prepare chat engine
        tokenizer = NexaMindTokenizer()
        tokenizer.train([
            "বাংলাদেশের রাজধানী ঢাকা।",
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

        engine = NexaMindChatEngine(
            model,
            tokenizer,
            memory_path=str(folder / "memory.json"),
            knowledge=reloaded,
            retrieval_minimum_score=0.35
        )

        captured = {}

        def fake_generate(prompt, max_new_tokens=40):
            captured["prompt"] = prompt
            return "ঢাকা"

        engine.generator.generate = fake_generate

        # 5. Ask about the newly learned fact
        answer = engine.ask(
            "বাংলাদেশের রাজধানী কী?",
            max_new_tokens=3
        )

        assert answer == "ঢাকা"
        print("PASS: Answer Generated", flush=True)

        # 6. Confirm learned fact reached the prompt
        prompt = captured.get("prompt", "")

        assert "Relevant knowledge:" in prompt
        assert "বাংলাদেশের রাজধানী" in prompt
        assert "ঢাকা" in prompt
        print("PASS: Learned Information Retrieved", flush=True)

        # 7. Verify conversation history
        assert len(engine.get_history()) == 2
        print("PASS: Learning and Chat History", flush=True)

    print("=== ALL 7 LEARNING AND RECALL TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
