import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)


def run_tests():
    print("=== Neural Conversation Engine Tests ===")

    torch.manual_seed(42)

    tokenizer = NexaMindTokenizer()
    tokenizer.train([
        "আমি NexaMind তৈরি করছি।",
        "তোমার নাম কী?",
        "আমি ভালো আছি।",
        "তুমি কী করতে পারো?",
        "বাংলাদেশের রাজধানী ঢাকা।"
    ])

    vocab_size = len(tokenizer.token_to_id)

    model = NexaMindTransformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=4,
        num_layers=1,
        max_seq_len=64,
        dropout=0.0
    )

    engine = NexaMindNeuralConversationEngine(
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=3,
        temperature=1.0,
        top_k=5
    )

    result = engine.process("")
    assert isinstance(result, str)
    assert engine.message_count() == 0
    print("PASS: Empty Message")

    response = engine.process("আমি কে?")
    assert isinstance(response, str)
    assert response.strip()
    print("PASS: Valid Message")

    history = engine.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    print("PASS: Conversation History")

    assert engine.message_count() == 2
    print("PASS: Message Count")

    engine.process("তোমার নাম কী?")
    assert engine.message_count() == 4
    print("PASS: Multiple Messages")

    before = [
        parameter.detach().clone()
        for parameter in model.parameters()
    ]

    engine.process("তুমি কী করতে পারো?")

    after = list(model.parameters())

    assert all(
        torch.equal(old, new)
        for old, new in zip(before, after)
    )
    print("PASS: Model Weights Unchanged")

    engine.clear_history()
    assert engine.message_count() == 0
    assert len(engine.get_history()) == 0
    print("PASS: Clear History")

    print("=== ALL NEURAL CONVERSATION TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
