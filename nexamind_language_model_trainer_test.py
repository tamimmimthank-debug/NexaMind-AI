import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset
from nexamind_dataloader import NexaMindDataLoader
from nexamind_language_model import NexaMindLanguageModel
from nexamind_language_model_trainer import NexaMindLanguageModelTrainer


def create_trainer(epochs=2):

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful.",
        "NexaMind একটি নিজস্ব AI প্রকল্প।"
    ]

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    language_dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=30
    )
    language_dataset.prepare(texts)

    torch_dataset = NexaMindTorchDataset(language_dataset)

    loader = NexaMindDataLoader(
        torch_dataset,
        batch_size=2,
        shuffle=False
    )

    model = NexaMindLanguageModel(
        vocab_size=len(tokenizer.vocab),
        embedding_dim=32,
        hidden_size=64,
        num_layers=1
    )

    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=loader,
        learning_rate=0.001,
        epochs=epochs
    )

    return trainer


def run_tests():

    print("=== Language Model Trainer Tests ===")

    # 1. Trainer Creation
    trainer = create_trainer()
    assert trainer is not None
    print("PASS: Trainer Creation")

    # 2. Model Assignment
    assert trainer.model is not None
    print("PASS: Model Assignment")

    # 3. Optimizer Creation
    assert isinstance(trainer.optimizer, torch.optim.Adam)
    print("PASS: Optimizer Creation")

    # 4. Criterion Creation
    assert isinstance(trainer.criterion, torch.nn.CrossEntropyLoss)
    print("PASS: Criterion Creation")

    # 5. Single Epoch
    result = trainer.train_epoch()
    assert result["loss"] > 0
    assert result["steps"] == 2
    print("PASS: Single Epoch")

    # 6. Training
    training_result = trainer.train()
    assert training_result["training_successful"] is True
    assert training_result["epochs"] == 2
    print("PASS: Training")

    # 7. Training History
    history = trainer.get_history()
    assert len(history) == 2
    assert "loss" in history[0]
    print("PASS: Training History")

    # 8. Training Statistics
    stats = trainer.get_statistics()
    assert stats["epochs"] == 2
    assert stats["training_steps"] > 0
    print("PASS: Training Statistics")

    # 9. Loss Validity
    assert torch.isfinite(
        torch.tensor(training_result["final_loss"])
    )
    print("PASS: Loss Validity")

    # 10. Invalid Epochs
    try:
        NexaMindLanguageModelTrainer(
            model=trainer.model,
            dataloader=trainer.dataloader,
            epochs=0
        )
        assert False
    except ValueError:
        pass

    print("PASS: Invalid Epochs")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
