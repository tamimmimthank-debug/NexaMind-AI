from nexamind_tokenizer import NexaMindTokenizer
from nexamind_language_model_dataset import NexaMindLanguageModelDataset


def run_tests():
    print("=== Language Model Dataset Tests ===")

    texts = [
        "আমি NexaMind তৈরি করছি।",
        "আমি বাংলা ভাষা শিখছি।",
        "Artificial Intelligence is useful."
    ]

    tokenizer = NexaMindTokenizer()
    tokenizer.train(texts)

    dataset = NexaMindLanguageModelDataset(
        tokenizer=tokenizer,
        max_length=20
    )

    # 1. Prepare Dataset
    stats = dataset.prepare(texts)
    assert stats["processed_texts"] == 3
    print("PASS: Prepare Dataset")

    # 2. Input Sequences
    assert len(dataset.get_inputs()) == 3
    print("PASS: Input Sequences")

    # 3. Target Sequences
    assert len(dataset.get_targets()) == 3
    print("PASS: Target Sequences")

    # 4. Input and Target Alignment
    for x, y in zip(
        dataset.get_inputs(),
        dataset.get_targets()
    ):
        assert len(x) == len(y)
        assert x[1:] == y[:-1]
    print("PASS: Input Target Alignment")

    # 5. Get Item
    item = dataset.get_item(0)
    assert "input_ids" in item
    assert "target_ids" in item
    print("PASS: Get Item")

    # 6. Dataset Statistics
    stats = dataset.get_statistics()
    assert stats["total_samples"] == 3
    print("PASS: Dataset Statistics")

    # 7. Empty Text Handling
    stats = dataset.prepare(["", "আমি ভালো আছি।"])
    assert stats["processed_texts"] == 1
    print("PASS: Empty Text Handling")

    # 8. Invalid Input
    try:
        dataset.prepare("invalid")
        assert False
    except TypeError:
        pass
    print("PASS: Invalid Input")

    # 9. Invalid Index
    try:
        dataset.get_item(100)
        assert False
    except IndexError:
        pass
    print("PASS: Invalid Index")

    # 10. Clear Dataset
    dataset.clear()
    assert len(dataset) == 0
    print("PASS: Clear Dataset")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
