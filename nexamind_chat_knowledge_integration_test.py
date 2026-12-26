
import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_chat_engine import NexaMindChatEngine


class MockKnowledge:

    def get_all(self):
        return [
            {
                "topic": "NexaMind",
                "information": "NexaMind একটি স্বাধীন Local AI প্রকল্প।",
                "source": "test"
            }
        ]


def run_tests():
    print("=== Chat Knowledge Integration Tests ===", flush=True)

    torch.manual_seed(42)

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

    engine = NexaMindChatEngine(
        model,
        tokenizer,
        knowledge=MockKnowledge(),
        retrieval_minimum_score=0.35
    )

    captured = {}

    def fake_generate(prompt, max_new_tokens=40):
        captured["prompt"] = prompt
        return "পরীক্ষামূলক উত্তর"

    engine.generator.generate = fake_generate

    response = engine.ask(
        "NexaMind কী?",
        max_new_tokens=3
    )

    assert response == "পরীক্ষামূলক উত্তর"
    print("PASS: Chat Response", flush=True)

    assert "Relevant knowledge:" in captured["prompt"]
    print("PASS: Knowledge Context Added", flush=True)

    assert "NexaMind" in captured["prompt"]
    assert "স্বাধীন Local AI প্রকল্প" in captured["prompt"]
    print("PASS: Retrieved Knowledge Reached Generator", flush=True)

    assert len(engine.get_history()) == 2
    print("PASS: Conversation History", flush=True)

    print("=== ALL 4 INTEGRATION TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    run_tests()
