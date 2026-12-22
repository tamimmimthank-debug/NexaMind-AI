import tempfile
import json
from pathlib import Path

from nexamind_dataset import NexaMindDataset


def run_tests():
    print("=== NexaMind Dataset Tests ===")

    with tempfile.TemporaryDirectory() as folder:

        loader = NexaMindDataset(folder)

        # 1. Add text
        assert loader.add_text("আমি NexaMind তৈরি করছি।")
        print("PASS: Add Text")

        # 2. Load TXT
        texts = loader.load_all()
        assert len(texts) == 1
        assert texts[0] == "আমি NexaMind তৈরি করছি।"
        print("PASS: TXT Loading")

        # 3. JSON loading
        json_path = Path(folder) / "extra.json"
        json_path.write_text(
            json.dumps(
                {"texts": ["Hello NexaMind", "আমি AI শিখছি"]},
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        json_texts = loader.load_file(json_path)
        assert len(json_texts) == 2
        print("PASS: JSON Loading")

        # 4. Statistics
        stats = loader.statistics(
            texts + json_texts
        )

        assert stats["total_texts"] == 3
        assert stats["total_characters"] > 0
        assert stats["bangla_texts"] == 2
        assert stats["english_texts"] == 1
        print("PASS: Dataset Statistics")

        # 5. Invalid text
        try:
            loader.add_text("")
            raise AssertionError("Empty text accepted")
        except ValueError:
            pass

        print("PASS: Invalid Text Handling")

        # 6. Missing directory
        missing = NexaMindDataset(
            Path(folder) / "missing"
        )

        assert missing.load_all() == []
        print("PASS: Missing Directory Handling")

    print("=== ALL DATASET TESTS PASSED ===")
