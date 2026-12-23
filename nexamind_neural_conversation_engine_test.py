import copy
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

    model = NexaMindTransformer(
        vocab_size=tokenizer.vocab_size,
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

    # 1. Empty message
    result = engine.process("")
    assert isinstance(result, str)
    assert engine.message_count() == 0
    print("PASS: Empty Message")

    # 2. Valid message
    response = engine.process("আমি কে?")
    assert isinstance(response, str)
    assert len(response.strip()) > 0
    print("PASS: Valid Message")

    # 3. Conversation history
    history = engine.get_history()
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    print("PASS: Conversation History")

    # 4. Message count
    assert engine.message_count() == 2
    print("PASS: Message Count")

    # 5. Multiple messages
    engine.process("তোমার নাম কী?")
    assert engine.message_count() == 4
    print("PASS: Multiple Messages")

    # 6. Model weights unchanged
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

    # 7. Clear history
    engine.clear_history()
    assert engine.message_count() == 0
    assert len(engine.get_history()) == 0
    print("PASS: Clear History")

    print("=== ALL NEURAL CONVERSATION TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
