import torch

from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset
from nexamind_torch_dataset import NexaMindTorchDataset


def run_tests():

    print("=== Torch Dataset Tests ===")

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful."
    ]

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    language_dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=20
    )
    language_dataset.prepare(texts)

    dataset = NexaMindTorchDataset(language_dataset)

    # 1. Dataset Length
    assert len(dataset) == 3
    print("PASS: Dataset Length")

    # 2. Get Item
    item = dataset[0]
    assert "input_ids" in item
    assert "target_ids" in item
    print("PASS: Get Item")

    # 3. Tensor Types
    assert isinstance(item["input_ids"], torch.Tensor)
    assert isinstance(item["target_ids"], torch.Tensor)
    print("PASS: Tensor Types")

    # 4. Tensor Data Types
    assert item["input_ids"].dtype == torch.long
    assert item["target_ids"].dtype == torch.long
    print("PASS: Tensor Data Types")

    # 5. Input Target Alignment
    for i in range(len(dataset)):
        sample = dataset[i]
        assert len(sample["input_ids"]) == len(sample["target_ids"])
    print("PASS: Input Target Alignment")

    # 6. Invalid Index
    try:
        dataset[100]
        assert False
    except IndexError:
        pass
    print("PASS: Invalid Index")

    # 7. Invalid Index Type
    try:
        dataset["0"]
        assert False
    except TypeError:
        pass
    print("PASS: Invalid Index Type")

    # 8. Dataset Statistics
    stats = dataset.get_statistics()
    assert stats["total_samples"] == 3
    assert stats["total_input_tokens"] > 0
    print("PASS: Dataset Statistics")

    # 9. Batch Creation
    batch = dataset.collate_fn([
        dataset[0],
        dataset[1]
    ])
    assert batch["input_ids"].shape[0] == 2
    assert batch["target_ids"].shape[0] == 2
    print("PASS: Batch Creation")

    # 10. Attention Mask
    mask = batch["attention_mask"]
    assert mask.shape == batch["input_ids"].shape
    assert torch.all((mask == 0) | (mask == 1))
    print("PASS: Attention Mask")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
