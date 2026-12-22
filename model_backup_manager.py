import shutil
from pathlib import Path
from datetime import datetime


class NexaMindModelBackupManager:

    def __init__(
        self,
        model_path,
        backup_dir="data/backups",
        max_backups=3
    ):
        self.model_path = Path(model_path)
        self.backup_dir = Path(backup_dir)
        self.max_backups = max(1, int(max_backups))

    def list_backups(self):
        if not self.backup_dir.exists():
            return []

        return sorted(
            self.backup_dir.glob("model_backup_*.json"),
            key=lambda path: path.stat().st_mtime,
            reverse=True
        )

    def create_backup(self):
        if not self.model_path.is_file():
            return None

        self.backup_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        backup_path = (
            self.backup_dir /
            f"model_backup_{timestamp}.json"
        )

        shutil.copy2(self.model_path, backup_path)

        backups = self.list_backups()

        for old_backup in backups[self.max_backups:]:
            old_backup.unlink()

        return str(backup_path)

    def restore_backup(self, backup_path=None):
        if backup_path is None:
            backups = self.list_backups()

            if not backups:
                return False

            backup_path = backups[0]

        backup_path = Path(backup_path)

        if not backup_path.is_file():
            return False

        self.model_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        shutil.copy2(backup_path, self.model_path)

        return True
