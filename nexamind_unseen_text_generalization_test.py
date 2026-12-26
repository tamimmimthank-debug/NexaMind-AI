
import torch
import torch.nn.functional as F

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset
from nexamind_dataloader import NexaMindDataLoader
from nexamind_transformer import NexaMindTransformer
from nexamind_language_model_trainer import (
    NexaMindLanguageModelTrainer
)


def evaluate(model, dataloader, pad_id):
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    correct = 0

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch["input_ids"]
            targets = batch["target_ids"]

            logits = model(inputs)

            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                targets.reshape(-1),
                ignore_index=pad_id
            )

            valid = targets != pad_id
            predictions = logits.argmax(dim=-1)
            count = valid.sum().item()

            if count == 0:
                continue

            total_loss += loss.item() * count
            total_tokens += count
            correct += (
                (predictions == targets) & valid
            ).sum().item()

    if total_tokens == 0:
        raise ValueError("Evaluation dataset contains no valid tokens.")

    return {
        "loss": total_loss / total_tokens,
        "accuracy": correct / total_tokens
    }


def run_tests():
    print("=== Unseen Text Generalization Tests ===")

    torch.manual_seed(42)

    training_texts = [
        "আমি বাংলা ভাষা শিখছি।",
        "আমি NexaMind তৈরি করছি।",
        "NexaMind একটি AI প্রকল্প।",
        "আমি নতুন শব্দ শিখতে চাই।",
        "বাংলা ভাষা অনেক সুন্দর।",
        "আমি AI নিয়ে কাজ করছি।"
    ]

    unseen_texts = [
        "আমি বাংলা AI তৈরি করছি।",
        "NexaMind বাংলা ভাষা শিখছে।"
    ]

    # 1. Train tokenizer only on training texts
    tokenizer = NexaMindTokenizer()
    vocab_size = tokenizer.train(training_texts)

    assert vocab_size > 4
    print("PASS: Training Vocabulary Creation")

    # 2. Check unseen text tokenization
    encoded = [
        tokenizer.encode(text)
        for text in unseen_texts
    ]

    unk_id = tokenizer.vocab[tokenizer.UNK]

    assert all(len(sequence) >= 2 for sequence in encoded)
    assert all(
        all(0 <= token_id < vocab_size for token_id in sequence)
        for sequence in encoded
    )

    # Unknown words should be mapped to UNK.
    assert any(
        unk_id in sequence
        for sequence in encoded
    )

    print("PASS: Unseen Text Vocabulary Compatibility")

    # 3. Prepare training dataset
    train_data = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=32
    )
    train_stats = train_data.prepare(training_texts)

    assert train_stats["processed_texts"] == len(training_texts)
    print("PASS: Training Dataset Preparation")

    # 4. Prepare unseen evaluation dataset
    test_data = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=32
    )
    test_stats = test_data.prepare(unseen_texts)

    assert test_stats["processed_texts"] == len(unseen_texts)
    print("PASS: Unseen Dataset Preparation")

    pad_id = tokenizer.vocab[tokenizer.PAD]

    train_torch = NexaMindTorchDataset(
        train_data,
        pad_token_id=pad_id
    )
    test_torch = NexaMindTorchDataset(
        test_data,
        pad_token_id=pad_id
    )

    train_loader = NexaMindDataLoader(
        train_torch,
        batch_size=2,
        shuffle=False
    )
    test_loader = NexaMindDataLoader(
        test_torch,
        batch_size=2,
        shuffle=False
    )

    # 5. Create model
    model = NexaMindTransformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
        dropout=0.0
    )

    print("PASS: Generalization Model Creation")

    # 6. Evaluate before training
    initial = evaluate(model, test_loader, pad_id)

    assert torch.isfinite(torch.tensor(initial["loss"]))
    print("PASS: Initial Unseen Evaluation")

    # 7. Train only on training texts
    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=train_loader,
        learning_rate=0.003,
        epochs=60,
        pad_token_id=pad_id
    )

    result = trainer.train()

    assert result["training_successful"]
    print("PASS: Training Without Unseen Text")

    # 8. Evaluate on unseen texts
    final = evaluate(model, test_loader, pad_id)

    assert torch.isfinite(torch.tensor(final["loss"]))
    assert 0.0 <= final["accuracy"] <= 1.0

    print("PASS: Unseen Text Evaluation")

    print(f"Unseen Initial Loss: {initial['loss']:.6f}")
    print(f"Unseen Final Loss:   {final['loss']:.6f}")
    print(f"Unseen Accuracy:     {final['accuracy']:.2%}")

    # 9. Verify prediction output
    sample = next(iter(test_loader))

    model.eval()
    with torch.no_grad():
        logits = model(sample["input_ids"])
        predictions = logits.argmax(dim=-1)

    assert predictions.shape == sample["target_ids"].shape
    assert torch.all(predictions < vocab_size)

    print("PASS: Unseen Next Token Prediction")

    print("=== ALL 9 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
