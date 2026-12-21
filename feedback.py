
import json
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FEEDBACK_FILE = DATA_DIR / "feedback.json"


class NexaMindFeedback:
    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.feedback = self._load()

    def _load(self):
        if not FEEDBACK_FILE.exists():
            return []

        try:
            with FEEDBACK_FILE.open("r", encoding="utf-8") as file:
                data = json.load(file)
                return data if isinstance(data, list) else []
        except (json.JSONDecodeError, OSError):
            return []

    def _save(self):
        temp_file = FEEDBACK_FILE.with_suffix(".tmp")
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(self.feedback, file, ensure_ascii=False, indent=2)
        temp_file.replace(FEEDBACK_FILE)

    def add_feedback(self, question, answer, rating, comment=""):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("প্রশ্ন খালি রাখা যাবে না")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("উত্তর খালি রাখা যাবে না")
        if not isinstance(rating, int) or not 1 <= rating <= 5:
            raise ValueError("রেটিং ১ থেকে ৫-এর মধ্যে পূর্ণসংখ্যা হতে হবে")

        entry = {
            "id": len(self.feedback) + 1,
            "question": question.strip(),
            "answer": answer.strip(),
            "rating": rating,
            "comment": str(comment).strip(),
            "created_at": datetime.now().isoformat(timespec="seconds")
        }

        self.feedback.append(entry)
        self._save()
        return entry

    def get_all(self):
        return list(self.feedback)

    def get_low_rated(self, maximum_rating=2):
        return [
            item for item in self.feedback
            if item["rating"] <= maximum_rating
        ]

    def average_rating(self):
        if not self.feedback:
            return 0
        return round(
            sum(item["rating"] for item in self.feedback) / len(self.feedback),
            2
        )

    def count(self):
        return len(self.feedback)
