
import os
from pathlib import Path


class NexaMindGoogleDriveStorage:

    def __init__(
        self,
        folder_name="NexaMind-AI/persistent_model",
        mount_point="/content/drive"
    ):
        self.mount_point = Path(mount_point)
        self.folder_name = Path(folder_name)

        if self.folder_name.is_absolute() or ".." in self.folder_name.parts:
            raise ValueError("Invalid Google Drive folder path")

        self.storage_dir = (
            self.mount_point / "MyDrive" / self.folder_name
        )

    def mount(self):
        try:
            from google.colab import drive
        except ImportError as exc:
            raise RuntimeError(
                "Google Drive mounting requires Google Colab"
            ) from exc

        self.mount_point.mkdir(parents=True, exist_ok=True)

        drive.mount(
            str(self.mount_point),
            force_remount=False
        )

        return True

    def prepare(self):
        self.storage_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        test_file = self.storage_dir / ".nexamind_write_test"

        try:
            test_file.write_text(
                "NexaMind storage is writable",
                encoding="utf-8"
            )

            test_file.unlink()

        except OSError as exc:
            raise RuntimeError(
                f"Google Drive storage is not writable: {exc}"
            ) from exc

        os.environ["NEXAMIND_STORAGE_DIR"] = str(
            self.storage_dir
        )

        return str(self.storage_dir)

    def get_path(self, filename):
        name = Path(filename)

        if name.name != filename or filename in ("", ".", ".."):
            raise ValueError("Only a filename is allowed")

        return self.storage_dir / filename

    def mount_and_prepare(self):
        self.mount()
        return self.prepare()


if __name__ == "__main__":
    storage = NexaMindGoogleDriveStorage()

    path = storage.mount_and_prepare()

    print("PASS: Google Drive Mounted")
    print("PASS: Storage Directory Prepared")
    print("Persistent Storage:", path)
