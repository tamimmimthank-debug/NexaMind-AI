from pathlib import Path
import tempfile

from model_manager import NexaMindModelManager
from model_backup_manager import NexaMindModelBackupManager


def run_tests():
    print("=== Automatic Backup Recovery Test ===")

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
        print("PASS: Automatic Backup Created")

        backup_manager = NexaMindModelBackupManager(
            model_path,
            backup_dir
        )

        model_path.write_text("CORRUPTED MODEL")
        print("PASS: Corrupted Model Simulation")

        assert backup_manager.restore_backup()
        print("PASS: Backup Restoration")

        recovered = NexaMindModelManager()
        recovered.model_path = str(model_path)

        assert recovered.load()
        assert recovered.model.get_architecture()["input_size"] == 2

        print("PASS: Recovered Model Validation")

    print("সব Automatic Backup Recovery Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
