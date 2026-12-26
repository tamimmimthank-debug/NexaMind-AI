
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


def evaluate_model(model, dataloader, pad_token_id):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"]
            targets = batch["target_ids"]

            logits = model(input_ids)

            loss = F.cross_entropy(
                logits.reshape(-1, model.vocab_size),
                targets.reshape(-1),
                ignore_index=pad_token_id
            )

            valid = targets != pad_token_id
            predictions = logits.argmax(dim=-1)

            total_loss += loss.item()
            correct += (
                (predictions == targets) & valid
            ).sum().item()
            total += valid.sum().item()

    return {
        "loss": total_loss / len(dataloader),
        "accuracy": correct / total if total else 0.0
    }


def run_tests():
    print("=== Real Text Learning Quality Tests ===")

    torch.manual_seed(42)

    texts = [
        "আমি বাংলা ভাষা শিখছি।",
        "আমি NexaMind তৈরি করছি।",
        "NexaMind একটি AI প্রকল্প।",
        "আমি নতুন শব্দ শিখতে চাই।"
    ]

    tokenizer = NexaMindTokenizer()
    vocab_size = tokenizer.train(texts)

    language_dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=32
    )
    language_dataset.prepare(texts)

    torch_dataset = NexaMindTorchDataset(
        language_dataset,
        pad_token_id=tokenizer.vocab[tokenizer.PAD]
    )

    dataloader = NexaMindDataLoader(
        dataset=torch_dataset,
        batch_size=2,
        shuffle=False
    )

    pad_id = tokenizer.vocab[tokenizer.PAD]

    model = NexaMindTransformer(
        vocab_size=vocab_size,
        d_model=32,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
        dropout=0.0
    )

    # 1. Initial learning quality
    initial = evaluate_model(
        model, dataloader, pad_id
    )
    print("PASS: Initial Evaluation")

    # 2. Train model
    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=dataloader,
        learning_rate=0.005,
        epochs=60,
        pad_token_id=pad_id
    )

    result = trainer.train()

    assert result["training_successful"]
    print("PASS: Model Training")

    # 3. Evaluate after training
    final = evaluate_model(
        model, dataloader, pad_id
    )

    assert torch.isfinite(torch.tensor(final["loss"]))
    print("PASS: Final Evaluation")

    # 4. Check loss improvement
    print(f"Initial Loss: {initial['loss']:.6f}")
    print(f"Final Loss:   {final['loss']:.6f}")

    assert final["loss"] < initial["loss"]
    print("PASS: Training Loss Improvement")

    # 5. Check next-token prediction accuracy
    print(f"Initial Accuracy: {initial['accuracy']:.2%}")
    print(f"Final Accuracy:   {final['accuracy']:.2%}")

    assert final["accuracy"] > initial["accuracy"]
    print("PASS: Prediction Accuracy Improvement")

    # 6. Validate prediction output
    sample = next(iter(dataloader))
    model.eval()

    with torch.no_grad():
        predictions = model(sample["input_ids"]).argmax(dim=-1)

    assert predictions.shape == sample["target_ids"].shape
    assert torch.all(predictions >= 0)
    assert torch.all(predictions < vocab_size)

    print("PASS: Next Token Prediction")

    print("=== ALL 6 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
