import json
import tempfile
from pathlib import Path

from nexamind_dataset import NexaMindDataset


def run_tests():
    print("=== NexaMind Dataset Tests ===")

    with tempfile.TemporaryDirectory() as folder:

        loader = NexaMindDataset(folder)

        # 1. Add Text
        assert loader.add_text("আমি NexaMind তৈরি করছি।")
        print("PASS: Add Text")

        # 2. TXT Loading
        texts = loader.load_all()

        assert len(texts) == 1
        assert texts[0] == "আমি NexaMind তৈরি করছি।"
        print("PASS: TXT Loading")

        # 3. JSON Loading
        json_path = Path(folder) / "extra.json"

        json_path.write_text(
            json.dumps(
                {
                    "texts": [
                        "Hello NexaMind",
                        "আমি AI শিখছি"
                    ]
                },
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        json_texts = loader.load_file(json_path)

        assert len(json_texts) == 2
        print("PASS: JSON Loading")

        # 4. Dataset Statistics
        all_texts = texts + json_texts
        stats = loader.statistics(all_texts)

        assert stats["total_texts"] == len(all_texts)
        assert stats["total_characters"] == sum(
            len(text) for text in all_texts
        )

        assert stats["bangla_texts"] == sum(
            any("\u0980" <= char <= "\u09FF" for char in text)
            for text in all_texts
        )

        assert stats["english_texts"] == sum(
            any("a" <= char.lower() <= "z" for char in text)
            for text in all_texts
        )

        print("PASS: Dataset Statistics")

        # 5. Invalid Text
        try:
            loader.add_text("")
            raise AssertionError("Empty text was accepted")
        except ValueError:
            print("PASS: Invalid Text")

        # 6. Missing Directory
        missing = NexaMindDataset(
            str(Path(folder) / "missing")
        )

        assert missing.load_all() == []
        print("PASS: Missing Directory")

        # 7. Unsupported File
        unsupported = Path(folder) / "test.csv"
        unsupported.write_text("test", encoding="utf-8")

        try:
            loader.load_file(unsupported)
            raise AssertionError("Unsupported file was accepted")
        except ValueError:
            print("PASS: Unsupported File")

    print("=== ALL DATASET TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
