import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset
from nexamind_dataloader import NexaMindDataLoader


def run_tests():

    print("=== DataLoader Tests ===")

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful.",
        "NexaMind একটি AI প্রকল্প।"
    ]

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    language_dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=20
    )
    language_dataset.prepare(texts)

    dataset = NexaMindTorchDataset(language_dataset)

    # 1. Basic Loader
    loader = NexaMindDataLoader(
        dataset,
        batch_size=2,
        shuffle=False
    )
    assert len(loader) == 2
    print("PASS: Basic Loader")

    # 2. Batch Count
    batches = list(loader)
    assert len(batches) == 2
    print("PASS: Batch Count")

    # 3. Batch Size
    assert batches[0]["input_ids"].shape[0] == 2
    print("PASS: Batch Size")

    # 4. Remaining Samples
    assert batches[1]["input_ids"].shape[0] == 2
    print("PASS: Remaining Samples")

    # 5. Tensor Types
    assert isinstance(batches[0]["input_ids"], torch.Tensor)
    print("PASS: Tensor Types")

    # 6. Attention Mask
    assert "attention_mask" in batches[0]
    print("PASS: Attention Mask")

    # 7. Drop Last
    drop_loader = NexaMindDataLoader(
        dataset,
        batch_size=3,
        shuffle=False,
        drop_last=True
    )
    assert len(drop_loader) == 1
    print("PASS: Drop Last")

    # 8. Statistics
    stats = loader.get_statistics()
    assert stats["total_samples"] == 4
    assert stats["total_batches"] == 2
    print("PASS: Statistics")

    # 9. Get Dataset
    assert loader.get_dataset() is dataset
    print("PASS: Get Dataset")

    # 10. Get Loader
    assert loader.get_loader() is not None
    print("PASS: Get Loader")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
