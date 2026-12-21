
"""
NexaMind AI
Permanent Memory Engine
Version 0.1.0
"""

import json
from pathlib import Path
from datetime import datetime


class NexaMindMemory:

    def __init__(self, file_path=None):

        base_dir = Path(__file__).resolve().parent

        self.data_dir = base_dir / "data"
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = (
            Path(file_path)
            if file_path
            else self.data_dir / "memory.json"
        )

        self.memories = self.load()

    def load(self):

        if not self.file_path.exists():
            return []

        try:
            with self.file_path.open(
                "r", encoding="utf-8"
            ) as file:
                data = json.load(file)

            return data if isinstance(data, list) else []

        except (json.JSONDecodeError, OSError):
            return []

    def save(self):

        self.file_path.parent.mkdir(
            parents=True, exist_ok=True
        )

        temporary_path = self.file_path.with_suffix(".tmp")

        with temporary_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                self.memories,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary_path.replace(self.file_path)

    def remember(self, category, information):

        if not category or not information:
            return False

        record = {
            "category": str(category),
            "information": str(information),
            "created_at": datetime.now().isoformat()
        }

        self.memories.append(record)
        self.save()

        return True

    def recall(self, keyword=None):

        if not keyword:
            return list(self.memories)

        keyword = str(keyword).lower()

        return [
            item for item in self.memories
            if keyword in item["category"].lower()
            or keyword in item["information"].lower()
        ]

    def forget(self, index):

        if not isinstance(index, int):
            return False

        if index < 0 or index >= len(self.memories):
            return False

        self.memories.pop(index)
        self.save()

        return True

    def clear(self):

        self.memories = []
        self.save()

        return True

    def count(self):

        return len(self.memories)
