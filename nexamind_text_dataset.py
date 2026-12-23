import json
from pathlib import Path


class NexaMindTextDataset:

    def __init__(self, data=None):
        self.data = []

        if data is not None:
            self.add_many(data)

    def add_text(self, text):
        if not isinstance(text, str):
            raise TypeError("Text must be a string")

        text = text.strip()

        if not text:
            return False

        self.data.append(text)
        return True

    def add_many(self, texts):
        if not isinstance(texts, (list, tuple)):
            raise TypeError("Texts must be a list or tuple")

        added = 0

        for text in texts:
            if self.add_text(text):
                added += 1

        return added

    def load_txt(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(str(path))

        if not path.is_file():
            raise ValueError("Path must be a file")

        with path.open("r", encoding="utf-8") as file:
            return self.add_many(file.readlines())

    def save_txt(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            for text in self.data:
                file.write(text + "\n")

        return True

    def load_json(self, file_path):
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(str(path))

        with path.open("r", encoding="utf-8") as file:
            items = json.load(file)

        if not isinstance(items, list):
            raise ValueError("JSON dataset must be a list")

        return self.add_many(items)

    def save_json(self, file_path):
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                self.data,
                file,
                ensure_ascii=False,
                indent=2
            )

        return True

    def get_all(self):
        return list(self.data)

    def get_statistics(self):
        return {
            "total": len(self.data),
            "unique": len(set(self.data)),
            "duplicates": len(self.data) - len(set(self.data))
        }

    def clear(self):
        self.data.clear()
        return True

    def __len__(self):
        return len(self.data)
