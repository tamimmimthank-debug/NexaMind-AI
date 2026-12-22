
import tempfile
from pathlib import Path

from model_manager import NexaMindModelManager


def run_tests():
    print("=== NexaMind Persistence Validation Test ===")

    with tempfile.TemporaryDirectory() as folder:
        manager = NexaMindModelManager()

        manager.model_path = str(Path(folder) / "missing.json")
        assert manager.load() is False
        print("PASS: Missing File")

        corrupt_path = Path(folder) / "corrupt.json"
        corrupt_path.write_text("{invalid json", encoding="utf-8")
        manager.model_path = str(corrupt_path)
        assert manager.load() is False
        print("PASS: Corrupted File")

        assert manager.save() is False
        print("PASS: Empty Model Save Rejected")

        manager.model_path = str(Path(folder) / "valid.json")
        manager.create_model(2, 4, 2)
        assert manager.save() is True
        manager.model = None
        assert manager.load() is True
        print("PASS: Valid Model Persistence")

    print("\nসব Persistence Validation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
