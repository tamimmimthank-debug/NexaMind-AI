
import json
from pathlib import Path
from datetime import datetime


class NexaMindResponseMemory:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "response_memory.json"
        self.responses = self.load_data()

    def load_data(self):
        if not self.file_path.exists():
            return []

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def save_data(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(
                self.responses,
                file,
                ensure_ascii=False,
                indent=4
            )

    def save_response(self, question, answer, category="general"):
        if not isinstance(question, str) or not question.strip():
            return False

        if not isinstance(answer, str) or not answer.strip():
            return False

        record = {
            "question": question.strip(),
            "answer": answer.strip(),
            "category": category,
            "created_at": datetime.now().isoformat()
        }

        self.responses.append(record)
        self.save_data()

        return True

    def find_response(self, question):
        if not isinstance(question, str):
            return None

        question = question.strip().casefold()

        for item in reversed(self.responses):
            if item["question"].casefold() == question:
                return item

        return None

    def get_by_category(self, category):
        return [
            item for item in self.responses
            if item.get("category") == category
        ]

    def get_recent(self, limit=10):
        if limit <= 0:
            return []

        return self.responses[-limit:]

    def delete_response(self, question):
        if not isinstance(question, str):
            return False

        question = question.strip().casefold()
        old_count = len(self.responses)

        self.responses = [
            item for item in self.responses
            if item["question"].casefold() != question
        ]

        if len(self.responses) == old_count:
            return False

        self.save_data()
        return True

    def count(self):
        return len(self.responses)
