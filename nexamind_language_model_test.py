import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model import NexaMindLanguageModel


def run_tests():

    print("=== Language Model Tests ===")

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful."
    ]

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    vocab_size = len(tokenizer.vocab)

    model = NexaMindLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=64,
        hidden_size=128,
        num_layers=2
    )

    input_ids = torch.tensor(
        [
            tokenizer.encode(texts[0]),
            tokenizer.encode(texts[1])
        ],
        dtype=torch.long
    )

    # 1. Model Creation
    assert isinstance(model, torch.nn.Module)
    print("PASS: Model Creation")

    # 2. Forward Output
    output = model(input_ids)
    assert output.shape == (
        2,
        input_ids.shape[1],
        vocab_size
    )
    print("PASS: Forward Output")

    # 3. Output Data Type
    assert output.dtype == torch.float32
    print("PASS: Output Data Type")

    # 4. Parameter Count
    assert model.count_parameters() > 0
    print("PASS: Parameter Count")

    # 5. Configuration
    config = model.get_config()
    assert config["vocab_size"] == vocab_size
    print("PASS: Configuration")

    # 6. Attention Mask
    mask = torch.ones_like(input_ids)
    masked_output = model(input_ids, mask)
    assert masked_output.shape == output.shape
    print("PASS: Attention Mask")

    # 7. Loss Calculation
    loss = torch.nn.functional.cross_entropy(
        output.reshape(-1, vocab_size),
        input_ids.reshape(-1)
    )
    assert torch.isfinite(loss)
    print("PASS: Loss Calculation")

    # 8. Backpropagation
    model.zero_grad()
    loss.backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.grad is not None
    ]
    assert len(gradients) > 0
    print("PASS: Backpropagation")

    # 9. Optimizer Step
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )
    optimizer.step()
    print("PASS: Optimizer Step")

    # 10. Invalid Input
    try:
        model(torch.tensor([[vocab_size]], dtype=torch.long))
        assert False
    except ValueError:
        pass

    print("PASS: Invalid Input")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
