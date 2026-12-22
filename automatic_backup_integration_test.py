from pathlib import Path
import tempfile

from model_manager import NexaMindModelManager


def run_tests():
    print("=== Automatic Backup Integration Test ===")

    with tempfile.TemporaryDirectory() as folder:

        model_path = Path(folder) / "model.json"
        backup_dir = Path(folder) / "backups"

        manager = NexaMindModelManager()
        manager.model_path = str(model_path)
        manager.backup_dir = str(backup_dir)

        manager.create_model(2, 4, 2)
        assert manager.save()
        print("PASS: Initial Model Save")

        manager.create_model(3, 5, 1)
        assert manager.save()
        print("PASS: Updated Model Save")

        backups = list(backup_dir.glob("model_backup_*.json"))

        assert len(backups) == 1
        print("PASS: Automatic Backup Created")

        assert manager.load()
        assert manager.model.get_architecture()["input_size"] == 3
        print("PASS: Updated Model Load")

        assert manager.model_path == str(model_path)
        print("PASS: Custom Model Path")

    print("সব Automatic Backup Integration Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
