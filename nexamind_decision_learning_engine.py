import json
import os
from datetime import datetime, timezone


class NexaMindDecisionLearningEngine:
    VALID_OUTCOMES = {"successful", "unsuccessful", "neutral"}

    def __init__(self, file_path="data/decision_learning.json"):
        self.file_path = file_path
        self.lessons = []
        self.total_feedback = 0
        self.load()

    def _ensure_directory(self):
        directory = os.path.dirname(self.file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def load(self):
        try:
            if not os.path.exists(self.file_path):
                self.lessons = []
                return True

            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, list):
                self.lessons = []
                return False

            self.lessons = [
                item for item in data
                if isinstance(item, dict)
            ]
            self.total_feedback = len(self.lessons)
            return True

        except (OSError, json.JSONDecodeError):
            self.lessons = []
            return False

    def save(self):
        try:
            self._ensure_directory()
            temporary_path = self.file_path + ".tmp"

            with open(temporary_path, "w", encoding="utf-8") as file:
                json.dump(
                    self.lessons,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            os.replace(temporary_path, self.file_path)
            return True

        except OSError:
            return False

    def learn(
        self,
        decision_id,
        question,
        decision,
        outcome,
        lesson
    ):
        if not isinstance(decision_id, int) or decision_id < 1:
            return False

        if not isinstance(question, str) or not question.strip():
            return False

        if not isinstance(decision, str) or not decision.strip():
            return False

        if outcome not in self.VALID_OUTCOMES:
            return False

        if not isinstance(lesson, str) or not lesson.strip():
            return False

        record = {
            "id": len(self.lessons) + 1,
            "decision_id": decision_id,
            "question": question.strip(),
            "decision": decision.strip(),
            "outcome": outcome,
            "lesson": lesson.strip(),
            "created_at": datetime.now(timezone.utc).isoformat()
        }

        self.lessons.append(record)

        if not self.save():
            self.lessons.pop()
            return False

        self.total_feedback = len(self.lessons)
        return True

    def recall(self, keyword=None):
        if keyword is None:
            return list(self.lessons)

        if not isinstance(keyword, str):
            return []

        keyword = keyword.strip().lower()

        if not keyword:
            return list(self.lessons)

        return [
            item for item in self.lessons
            if keyword in item.get("question", "").lower()
            or keyword in item.get("decision", "").lower()
            or keyword in item.get("lesson", "").lower()
        ]

    def get_status(self):
        return {
            "total_lessons": len(self.lessons),
            "total_feedback": self.total_feedback,
            "storage_file": self.file_path,
            "loaded": True
        }

    def clear(self):
        previous = self.lessons
        self.lessons = []

        if not self.save():
            self.lessons = previous
            self.total_feedback = len(previous)
            return False

        self.total_feedback = 0
        return True
