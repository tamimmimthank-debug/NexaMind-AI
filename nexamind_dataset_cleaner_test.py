import tempfile
from pathlib import Path

from nexamind_dataset_cleaner import NexaMindDatasetCleaner


def run_tests():
    print("=== NexaMind Dataset Cleaner Tests ===")

    cleaner = NexaMindDatasetCleaner()

    assert cleaner.clean_text("  আমি   AI শিখছি  ") == "আমি AI শিখছি"
    print("PASS: Whitespace Cleaning")

    assert cleaner.clean_text("   ") is None
    print("PASS: Empty Text")

    assert cleaner.clean_text(None) is None
    print("PASS: Invalid Text")

    sample = [
        " আমি AI শিখছি ",
        "আমি AI শিখছি",
        "",
        "Hello   NexaMind",
        None
    ]

    result = cleaner.clean_dataset(sample)

    assert result == ["আমি AI শিখছি", "Hello NexaMind"]
    print("PASS: Dataset Cleaning")

    stats = cleaner.get_statistics()

    assert stats["original_count"] == 5
    assert stats["cleaned_count"] == 2
    assert stats["removed_empty"] == 2
    assert stats["removed_duplicates"] == 1
    print("PASS: Cleaning Statistics")

    try:
        cleaner.clean_dataset("invalid")
        assert False
    except TypeError:
        print("PASS: Invalid Dataset Handling")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "cleaned.txt"

        assert cleaner.save_dataset(result, path)
        assert path.exists()

        saved = path.read_text(encoding="utf-8").splitlines()
        assert saved == result

    print("PASS: Dataset Saving")
    print("=== ALL DATASET CLEANER TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
