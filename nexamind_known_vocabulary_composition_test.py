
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
            count = valid.sum().item()

            if count == 0:
                continue

            predictions = logits.argmax(dim=-1)

            total_loss += loss.item() * count
            total_tokens += count
            correct += (
                (predictions == targets) & valid
            ).sum().item()

    if total_tokens == 0:
        raise ValueError("No valid evaluation tokens")

    return {
        "loss": total_loss / total_tokens,
        "accuracy": correct / total_tokens
    }


def run_tests():
    print("=== Known Vocabulary Composition Tests ===")

    torch.manual_seed(42)

    training_texts = [
        "আমি বাংলা ভাষা শিখছি।",
        "আমি NexaMind তৈরি করছি।",
        "NexaMind একটি AI প্রকল্প।",
        "আমি নতুন শব্দ শিখতে চাই।",
        "বাংলা ভাষা অনেক সুন্দর।",
        "আমি AI নিয়ে কাজ করছি।"
    ]

    # New sentence using only previously known words.
    test_texts = [
        "আমি বাংলা ভাষা তৈরি করছি।"
    ]

    # 1. Train tokenizer
    tokenizer = NexaMindTokenizer()
    vocab_size = tokenizer.train(training_texts)

    assert vocab_size > 4
    print("PASS: Vocabulary Creation")

    # 2. Check test sentence vocabulary
    encoded = tokenizer.encode(test_texts[0])
    unk_id = tokenizer.vocab[tokenizer.UNK]

    assert len(encoded) >= 2
    assert unk_id not in encoded
    assert all(0 <= token_id < vocab_size for token_id in encoded)

    print("PASS: Known Vocabulary Coverage")

    # 3. Prepare training dataset
    train_data = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=32
    )

    train_stats = train_data.prepare(training_texts)

    assert train_stats["processed_texts"] == len(training_texts)
    print("PASS: Training Dataset Preparation")

    # 4. Prepare test dataset
    test_data = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=32
    )

    test_stats = test_data.prepare(test_texts)

    assert test_stats["processed_texts"] == len(test_texts)
    print("PASS: New Sentence Dataset Preparation")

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
        batch_size=1,
        shuffle=False
    )

    # 5. Create Transformer
    model = NexaMindTransformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
        dropout=0.0
    )

    assert model.vocab_size == vocab_size
    print("PASS: Model Creation")

    # 6. Evaluate before training
    initial = evaluate(model, test_loader, pad_id)

    assert torch.isfinite(torch.tensor(initial["loss"]))
    print("PASS: Initial Evaluation")

    # 7. Train only on training sentences
    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=train_loader,
        learning_rate=0.003,
        epochs=60,
        pad_token_id=pad_id
    )

    result = trainer.train()

    assert result["training_successful"]
    print("PASS: Model Training")

    # 8. Evaluate on the new sentence
    final = evaluate(model, test_loader, pad_id)

    assert torch.isfinite(torch.tensor(final["loss"]))
    assert 0.0 <= final["accuracy"] <= 1.0

    print("PASS: New Sentence Evaluation")

    print(f"Initial Loss: {initial['loss']:.6f}")
    print(f"Final Loss:   {final['loss']:.6f}")
    print(f"Accuracy:     {final['accuracy']:.2%}")

    # 9. Verify next-token predictions
    sample = next(iter(test_loader))

    model.eval()

    with torch.no_grad():
        logits = model(sample["input_ids"])
        predictions = logits.argmax(dim=-1)

    assert predictions.shape == sample["target_ids"].shape
    assert torch.all(predictions >= 0)
    assert torch.all(predictions < vocab_size)

    predicted_tokens = tokenizer.decode(
        predictions[0].tolist()
    )

    print("Predicted text:", predicted_tokens)
    print("PASS: Next Token Prediction")

    print("=== ALL 9 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
