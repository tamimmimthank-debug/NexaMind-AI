from pathlib import Path
import tempfile
import time

from model_backup_manager import NexaMindModelBackupManager


def run_tests():
    print("=== NexaMind Backup Rotation Test ===")

    with tempfile.TemporaryDirectory() as folder:
        model_path = Path(folder) / "model.json"
        backup_dir = Path(folder) / "backups"

        manager = NexaMindModelBackupManager(
            model_path,
            backup_dir,
            max_backups=2
        )

        model_path.write_text("version-1")
        assert manager.create_backup()
        print("PASS: First Backup")

        model_path.write_text("version-2")
        assert manager.create_backup()
        print("PASS: Second Backup")

        model_path.write_text("version-3")
        assert manager.create_backup()
        print("PASS: Third Backup")

        backups = manager.list_backups()
        assert len(backups) == 2
        print("PASS: Backup Rotation Limit")

        assert manager.restore_backup()
        assert model_path.read_text() == "version-3"
        print("PASS: Latest Backup Restore")

    print("সব Backup Rotation Test সফল হয়েছে!")


if __name__ == "__main__":
    run_tests()
