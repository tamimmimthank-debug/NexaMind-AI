import json
import os
from datetime import datetime, timezone


class NexaMindDecisionMemoryEngine:
    def __init__(self, file_path="data/decision_memory.json"):
        self.file_path = file_path
        self.decisions = []
        self.load()

    def _ensure_directory(self):
        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def load(self):
        try:
            if not os.path.exists(self.file_path):
                self.decisions = []
                return True

            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, list):
                self.decisions = []
                return False

            self.decisions = [
                item for item in data
                if isinstance(item, dict)
            ]
            return True

        except (OSError, json.JSONDecodeError):
            self.decisions = []
            return False

    def save(self):
        try:
            self._ensure_directory()

            temporary_path = self.file_path + ".tmp"

            with open(
                temporary_path, "w", encoding="utf-8"
            ) as file:
                json.dump(
                    self.decisions,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            os.replace(temporary_path, self.file_path)
            return True

        except OSError:
            return False

    def remember(self, question, decision, options=None):
        if not isinstance(question, str) or not question.strip():
            return False

        if not isinstance(decision, str) or not decision.strip():
            return False

        if options is not None and not isinstance(options, list):
            return False

        record = {
            "id": len(self.decisions) + 1,
            "question": question.strip(),
            "decision": decision.strip(),
            "options": options or [],
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        self.decisions.append(record)

        if not self.save():
            self.decisions.pop()
            return False

        return True

    def recall(self, keyword=None):
        if keyword is None:
            return list(self.decisions)

        if not isinstance(keyword, str):
            return []

        keyword = keyword.strip().lower()

        if not keyword:
            return list(self.decisions)

        return [
            item for item in self.decisions
            if keyword in item.get("question", "").lower()
            or keyword in item.get("decision", "").lower()
        ]

    def get_latest(self):
        if not self.decisions:
            return None

        return dict(self.decisions[-1])

    def get_status(self):
        return {
            "total_decisions": len(self.decisions),
            "storage_file": self.file_path,
            "loaded": True
        }

    def clear(self):
        previous = self.decisions
        self.decisions = []

        if not self.save():
            self.decisions = previous
            return False

        return True
