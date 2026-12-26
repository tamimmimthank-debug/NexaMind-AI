import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset
from nexamind_dataloader import NexaMindDataLoader
from nexamind_transformer import NexaMindTransformer
from nexamind_language_model_trainer import (
    NexaMindLanguageModelTrainer
)


def run_tests():

    print("=== Real Text Training Integration Tests ===")

    torch.manual_seed(42)

    texts = [
        "আমি NexaMind AI তৈরি করছি।",
        "আমি বাংলা ভাষায় কথা বলতে শিখছি।",
        "Artificial Intelligence can learn from text.",
        "NexaMind একটি স্বাধীন AI প্রকল্প।"
    ]

    # 1. Train tokenizer
    tokenizer = NexaMindTokenizer()
    vocab_size = tokenizer.train(texts)

    assert vocab_size > 4
    print("PASS: Tokenizer Training")

    # 2. Prepare language dataset
    language_dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=24
    )

    stats = language_dataset.prepare(texts)

    assert stats["processed_texts"] == len(texts)
    print("PASS: Language Dataset Preparation")

    # 3. Create PyTorch dataset
    torch_dataset = NexaMindTorchDataset(
        language_dataset,
        pad_token_id=tokenizer.vocab[tokenizer.PAD]
    )

    assert len(torch_dataset) == len(texts)
    print("PASS: PyTorch Dataset Creation")

    # 4. Create DataLoader
    dataloader = NexaMindDataLoader(
        dataset=torch_dataset,
        batch_size=2,
        shuffle=False
    )

    assert len(dataloader) == 2
    print("PASS: DataLoader Creation")

    # 5. Validate real text batches
    first_batch = next(iter(dataloader))

    assert first_batch["input_ids"].ndim == 2
    assert first_batch["target_ids"].shape == first_batch["input_ids"].shape
    assert first_batch["attention_mask"].shape == first_batch["input_ids"].shape

    assert torch.all(first_batch["input_ids"] < vocab_size)
    assert torch.all(first_batch["target_ids"] < vocab_size)

    print("PASS: Text Batch Validation")

    # 6. Create Transformer
    model = NexaMindTransformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=4,
        num_layers=1,
        max_seq_len=24,
        dropout=0.0
    )

    print("PASS: Transformer Creation")

    # 7. Connect trainer
    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=dataloader,
        learning_rate=0.001,
        epochs=2,
        pad_token_id=tokenizer.vocab[tokenizer.PAD]
    )

    print("PASS: Trainer Integration")

    # 8. Train on text
    result = trainer.train()

    assert result["training_successful"] is True
    assert result["epochs"] == 2
    assert result["training_steps"] == 4
    assert torch.isfinite(torch.tensor(result["final_loss"]))

    print("PASS: Real Text Model Training")

    # 9. Verify training history
    history = trainer.get_history()

    assert len(history) == 2
    assert all(
        torch.isfinite(torch.tensor(item["loss"]))
        for item in history
    )

    print("PASS: Training History")

    # 10. Verify statistics
    statistics = trainer.get_statistics()

    assert statistics["training_steps"] == 4
    assert statistics["final_loss"] is not None

    print("PASS: Training Statistics")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
