import tempfile
from pathlib import Path

from nexamind_dataset_splitter import NexaMindDatasetSplitter


def run_tests():
    print("=== NexaMind Dataset Splitter Tests ===")

    data = [f"Sample {i}" for i in range(100)]

    splitter = NexaMindDatasetSplitter(seed=42)

    # 1. Dataset Split
    result = splitter.split(data)

    assert len(result["train"]) == 80
    assert len(result["validation"]) == 10
    assert len(result["test"]) == 10
    print("PASS: Dataset Split")

    # 2. Total Data Preservation
    combined = (
        result["train"]
        + result["validation"]
        + result["test"]
    )

    assert sorted(combined) == sorted(data)
    print("PASS: Data Preservation")

    # 3. No Duplicate Items
    assert len(combined) == len(set(combined))
    print("PASS: Duplicate Check")

    # 4. Repeatability
    result_again = splitter.split(data)

    assert result == result_again
    print("PASS: Reproducible Split")

    # 5. Custom Ratios
    custom = splitter.split(
        data,
        train_ratio=0.7,
        validation_ratio=0.2,
        test_ratio=0.1
    )

    assert len(custom["train"]) == 70
    assert len(custom["validation"]) == 20
    assert len(custom["test"]) == 10
    print("PASS: Custom Ratios")

    # 6. Invalid Ratios
    try:
        splitter.split(data, 0.5, 0.3, 0.3)
        assert False
    except ValueError:
        print("PASS: Invalid Ratios")

    # 7. Invalid Dataset
    try:
        splitter.split("invalid")
        assert False
    except TypeError:
        print("PASS: Invalid Dataset")

    # 8. Save Split
    with tempfile.TemporaryDirectory() as folder:
        assert splitter.save_split(result, folder)

        for name in ("train", "validation", "test"):
            path = Path(folder) / f"{name}.txt"
            assert path.exists()

            saved = path.read_text(
                encoding="utf-8"
            ).splitlines()

            assert saved == result[name]

    print("PASS: Save Split")

    # 9. Statistics
    stats = splitter.get_statistics(result)

    assert stats == {
        "train": 80,
        "validation": 10,
        "test": 10
    }

    print("PASS: Split Statistics")

    print("=== ALL DATASET SPLITTER TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
