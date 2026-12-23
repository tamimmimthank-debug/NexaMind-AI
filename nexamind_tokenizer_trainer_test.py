import tempfile
from pathlib import Path

from nexamind_tokenizer_trainer import NexaMindTokenizerTrainer
from nexamind_text_dataset import NexaMindTextDataset


def run_tests():
    print("=== NexaMind Tokenizer Trainer Tests ===")

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful."
    ]

    trainer = NexaMindTokenizerTrainer()

    # 1. Basic Training
    stats = trainer.train(texts)
    assert stats["valid_texts"] == 3
    print("PASS: Basic Training")

    # 2. Vocabulary Creation
    assert len(trainer.tokenizer.vocab) > 4
    print("PASS: Vocabulary Creation")

    # 3. Training Statistics
    result = trainer.get_statistics()
    assert result["total_texts"] == 3
    print("PASS: Training Statistics")

    # 4. Dataset Training
    dataset = NexaMindTextDataset(texts)
    dataset_trainer = NexaMindTokenizerTrainer()
    result = dataset_trainer.train_from_dataset(dataset)
    assert result["valid_texts"] == 3
    print("PASS: Dataset Training")

    # 5. Empty Dataset
    try:
        trainer.train([])
        assert False
    except ValueError:
        pass
    print("PASS: Empty Dataset")

    # 6. Invalid Input
    try:
        trainer.train("invalid")
        assert False
    except TypeError:
        pass
    print("PASS: Invalid Input")

    # 7. Invalid Text Type
    try:
        trainer.train(["valid text", 123])
        assert False
    except TypeError:
        pass
    print("PASS: Invalid Text Type")

    # 8. Invalid Minimum Frequency
    try:
        trainer.train(texts, min_frequency=0)
        assert False
    except ValueError:
        pass
    print("PASS: Invalid Minimum Frequency")

    with tempfile.TemporaryDirectory() as folder:

        # 9. Save Tokenizer
        save_path = Path(folder) / "tokenizer.json"
        stats = trainer.train(texts, save_path=save_path)

        assert save_path.exists()
        assert stats["saved"] is True
        print("PASS: Save Tokenizer")

        # 10. Save Statistics
        assert trainer.get_statistics()["vocabulary_size"] > 0
        print("PASS: Saved Training Statistics")

    print("=== ALL 10 TOKENIZER TRAINER TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
