import json
from pathlib import Path


class NexaMindDataset:

    def __init__(self, data_path="data/dataset"):
        self.data_path = Path(data_path)

    def load_file(self, file_path):
        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(str(path))

        if path.suffix.lower() == ".txt":
            return self._load_txt(path)

        if path.suffix.lower() == ".json":
            return self._load_json(path)

        raise ValueError("Only TXT and JSON files are supported")

    def _load_txt(self, path):
        with path.open("r", encoding="utf-8") as file:
            return [
                line.strip()
                for line in file
                if line.strip()
            ]

    def _load_json(self, path):
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            texts = data
        elif isinstance(data, dict) and isinstance(data.get("texts"), list):
            texts = data["texts"]
        else:
            raise ValueError("JSON must contain a list or a texts list")

        if not all(isinstance(text, str) for text in texts):
            raise ValueError("Every dataset item must be text")

        return [text.strip() for text in texts if text.strip()]

    def load_all(self):
        if not self.data_path.is_dir():
            return []

        texts = []

        files = sorted(
            list(self.data_path.glob("*.txt"))
            + list(self.data_path.glob("*.json"))
        )

        for path in files:
            texts.extend(self.load_file(path))

        return texts

    def add_text(self, text, file_name="custom.txt"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Text cannot be empty")

        if Path(file_name).name != file_name:
            raise ValueError("Invalid file name")

        if Path(file_name).suffix.lower() != ".txt":
            raise ValueError("File name must end with .txt")

        self.data_path.mkdir(parents=True, exist_ok=True)

        path = self.data_path / file_name

        with path.open("a", encoding="utf-8") as file:
            file.write(text.strip() + "\n")

        return True

    def statistics(self, texts=None):
        if texts is None:
            texts = self.load_all()

        return {
            "total_texts": len(texts),
            "total_characters": sum(len(text) for text in texts),
            "bangla_texts": sum(
                any("\u0980" <= char <= "\u09FF" for char in text)
                for text in texts
            ),
            "english_texts": sum(
                any("a" <= char.lower() <= "z" for char in text)
                for text in texts
            )
        }
