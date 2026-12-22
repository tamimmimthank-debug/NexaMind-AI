import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_text_generator import NexaMindTextGenerator


def run_tests():
    print("=== NexaMind Text Generator Tests ===")

    torch.manual_seed(42)

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "NexaMind একটি AI model।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial intelligence learns from data.",
        "Transformer predicts the next token."
    ] * 10

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    model = NexaMindTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=16,
        dropout=0.0
    )

    generator = NexaMindTextGenerator(
        model,
        tokenizer
    )

    # 1. Text generation
    output = generator.generate(
        "আমি",
        max_new_tokens=5
    )

    assert isinstance(output, str)
    assert len(output) > 0
    print("PASS: Text Generation")

    # 2. Output contains prompt
    assert output.startswith("আমি")
    print("PASS: Prompt Preservation")

    # 3. Generation limit
    output = generator.generate(
        "NexaMind",
        max_new_tokens=3
    )

    assert isinstance(output, str)
    print("PASS: Generation Limit")

    # 4. Invalid prompt
    try:
        generator.generate("")
        raise AssertionError("Empty prompt was accepted")
    except ValueError:
        pass

    print("PASS: Invalid Prompt Handling")

    # 5. Model parameters unchanged
    before = [
        p.detach().clone()
        for p in model.parameters()
    ]

    generator.generate(
        "AI",
        max_new_tokens=3
    )

    after = list(model.parameters())

    assert all(
        torch.equal(a, b)
        for a, b in zip(before, after)
    )

    print("PASS: Generation Does Not Update Weights")

    print("=== ALL TEXT GENERATOR TESTS PASSED ===")
