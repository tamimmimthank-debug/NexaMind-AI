import tempfile
from pathlib import Path

import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_transformer import NexaMindTransformer
from nexamind_language_trainer import NexaMindLanguageTrainer


def run_tests():
    print("=== NexaMind Language Trainer Tests ===")

    torch.manual_seed(42)

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "NexaMind একটি নিজস্ব AI model।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial intelligence learns from data.",
        "Transformer predicts the next token.",
        "আমার নাম NexaMind।",
        "AI মানুষের ভাষা প্রক্রিয়া করতে পারে।",
        "We are training our own language model."
    ] * 5

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    model = NexaMindTransformer(
        vocab_size=len(tokenizer.vocab),
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=8,
        dropout=0.0
    )

    trainer = NexaMindLanguageTrainer(
        model,
        tokenizer,
        learning_rate=0.001,
        batch_size=4
    )

    # 1. Dataset
    dataset = trainer.prepare_dataset(texts)
    assert len(dataset) > 0
    print("PASS: Dataset Preparation")

    # 2. Training
    result = trainer.train(texts, epochs=2)

    assert result["total_epochs"] == 2
    assert torch.isfinite(
        torch.tensor(result["final_loss"])
    )
    print("PASS: Model Training")

    # 3. Training history
    assert len(trainer.history) == 2
    print("PASS: Training History")

    # 4. Checkpoint save and load
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint.pt"

        assert trainer.save_checkpoint(path)

        original = {
            key: value.clone()
            for key, value in model.state_dict().items()
        }

        with torch.no_grad():
            for parameter in model.parameters():
                parameter.add_(1.0)

        assert trainer.load_checkpoint(path)

        for key, value in model.state_dict().items():
            assert torch.allclose(value, original[key])

    print("PASS: Checkpoint Save and Load")

    print("=== ALL TRAINER TESTS PASSED ===")
