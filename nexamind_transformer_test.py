import torch
from nexamind_transformer import NexaMindTransformer


def run_tests():
    print("=== NexaMind Transformer Tests ===")

    torch.manual_seed(42)

    model = NexaMindTransformer(
        vocab_size=100,
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=16,
        dropout=0.0
    )

    # 1. Model output
    inputs = torch.randint(0, 100, (2, 8))
    logits = model(inputs)

    assert logits.shape == (2, 8, 100)
    print("PASS: Output Shape")

    # 2. Training loss
    targets = torch.randint(0, 100, (2, 8))
    result = model(inputs, targets)

    assert torch.isfinite(result["loss"])
    assert result["loss"].item() > 0
    print("PASS: Training Loss")

    # 3. Gradient verification
    model.zero_grad()
    result["loss"].backward()

    gradients = [
        p.grad for p in model.parameters()
        if p.requires_grad
    ]

    assert all(g is not None for g in gradients)
    assert all(torch.isfinite(g).all() for g in gradients)
    print("PASS: Gradient Verification")

    # 4. Causal attention check
    model.eval()

    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[1, 2, 9, 8]])

    with torch.no_grad():
        output_a = model(first)
        output_b = model(second)

    assert torch.allclose(
        output_a[:, :2, :],
        output_b[:, :2, :],
        atol=1e-6
    )
    print("PASS: Causal Attention")

    # 5. Parameter count
    count = model.count_parameters()
    assert count > 0

    print("Parameters:", count)
    print("PASS: Parameter Count")

    print("=== ALL TRANSFORMER TESTS PASSED ===")
