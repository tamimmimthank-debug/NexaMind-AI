import json
from pathlib import Path
from datetime import datetime


class NexaMindMemory:

    def __init__(self, memory_path="data/nexamind_memory.json"):
        self.memory_path = Path(memory_path)
        self.memory_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.memories = []
        self.load()

    def load(self):
        if not self.memory_path.exists():
            self.memories = []
            return True

        try:
            with self.memory_path.open(
                "r",
                encoding="utf-8"
            ) as file:
                data = json.load(file)

            if not isinstance(data, list):
                return False

            self.memories = data
            return True

        except (json.JSONDecodeError, OSError):
            return False

    def save(self):
        try:
            self.memory_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            temporary_path = self.memory_path.with_suffix(".tmp")

            with temporary_path.open(
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    self.memories,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            temporary_path.replace(self.memory_path)
            return True

        except OSError:
            return False

    def add_memory(self, content, category="general"):
        if not isinstance(content, str) or not content.strip():
            return False

        memory = {
            "id": len(self.memories) + 1,
            "content": content.strip(),
            "category": str(category),
            "created_at": datetime.now().isoformat()
        }

        self.memories.append(memory)

        if self.save():
            return memory

        self.memories.pop()
        return False

    def get_memories(self, category=None):
        if category is None:
            return list(self.memories)

        return [
            memory for memory in self.memories
            if memory.get("category") == category
        ]

    def search_memory(self, keyword):
        if not isinstance(keyword, str) or not keyword.strip():
            return []

        keyword = keyword.casefold()

        return [
            memory for memory in self.memories
            if keyword in memory.get("content", "").casefold()
        ]

    def delete_memory(self, memory_id):
        original = list(self.memories)

        self.memories = [
            memory for memory in self.memories
            if memory.get("id") != memory_id
        ]

        if len(original) == len(self.memories):
            return False

        if self.save():
            return True

        self.memories = original
        return False

    def count(self):
        return len(self.memories)
