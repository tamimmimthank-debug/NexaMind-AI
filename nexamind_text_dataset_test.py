import tempfile
from pathlib import Path

from nexamind_text_dataset import NexaMindTextDataset


def run_tests():
    print("=== NexaMind Text Dataset Tests ===")

    with tempfile.TemporaryDirectory() as folder:

        dataset = NexaMindTextDataset()

        # 1. Add Text
        assert dataset.add_text("আমি NexaMind তৈরি করছি।")
        print("PASS: Add Text")

        # 2. Empty Text
        assert dataset.add_text("   ") is False
        print("PASS: Empty Text")

        # 3. Add Multiple Texts
        count = dataset.add_many([
            "আমি AI শিখছি।",
            "বাংলা ভাষা সুন্দর।"
        ])
        assert count == 2
        print("PASS: Add Multiple Texts")

        # 4. Invalid Input
        try:
            dataset.add_text(123)
            assert False
        except TypeError:
            pass
        print("PASS: Invalid Input")

        # 5. Dataset Statistics
        stats = dataset.get_statistics()
        assert stats["total"] == 3
        assert stats["unique"] == 3
        print("PASS: Dataset Statistics")

        # 6. Save and Load TXT
        txt_path = Path(folder) / "dataset.txt"
        dataset.save_txt(txt_path)

        txt_dataset = NexaMindTextDataset()
        assert txt_dataset.load_txt(txt_path) == 3
        assert txt_dataset.get_all() == dataset.get_all()
        print("PASS: TXT Save and Load")

        # 7. Save and Load JSON
        json_path = Path(folder) / "dataset.json"
        dataset.save_json(json_path)

        json_dataset = NexaMindTextDataset()
        assert json_dataset.load_json(json_path) == 3
        assert json_dataset.get_all() == dataset.get_all()
        print("PASS: JSON Save and Load")

        # 8. Duplicate Statistics
        dataset.add_text("আমি AI শিখছি।")
        stats = dataset.get_statistics()
        assert stats["duplicates"] == 1
        print("PASS: Duplicate Statistics")

        # 9. Clear Dataset
        dataset.clear()
        assert len(dataset) == 0
        print("PASS: Clear Dataset")

        # 10. Missing File
        try:
            dataset.load_txt(Path(folder) / "missing.txt")
            assert False
        except FileNotFoundError:
            pass
        print("PASS: Missing File")

    print("=== ALL 10 TEXT DATASET TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
