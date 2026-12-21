
import json
from pathlib import Path
from datetime import datetime


class NexaMindModelCheckpoint:

    def __init__(self, directory="data/checkpoints"):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, state, name="checkpoint"):
        if not isinstance(state, dict):
            raise TypeError("Checkpoint state অবশ্যই dictionary হতে হবে।")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        file_path = self.directory / f"{name}_{timestamp}.json"

        checkpoint = {
            "name": name,
            "created_at": datetime.now().isoformat(),
            "state": state
        }

        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(
                checkpoint,
                file,
                ensure_ascii=False,
                indent=2
            )

        return str(file_path)

    def load_checkpoint(self, file_path):
        path = Path(file_path)

        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as file:
                checkpoint = json.load(file)

            if not isinstance(checkpoint, dict):
                return None

            return checkpoint

        except (json.JSONDecodeError, OSError):
            return None

    def list_checkpoints(self):
        return sorted(
            str(path)
            for path in self.directory.glob("*.json")
            if path.is_file()
        )

    def delete_checkpoint(self, file_path):
        path = Path(file_path)

        if not path.exists() or path.parent != self.directory:
            return False

        path.unlink()
        return True
