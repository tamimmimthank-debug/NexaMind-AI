
import json
import uuid
from pathlib import Path
from datetime import datetime


class NexaMindCorrectionManager:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "corrections.json"
        self.corrections = self.load_data()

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
                self.corrections,
                file,
                ensure_ascii=False,
                indent=4
            )

    def add_correction(
        self,
        question,
        wrong_answer,
        correct_answer
    ):
        question = question.strip()
        wrong_answer = wrong_answer.strip()
        correct_answer = correct_answer.strip()

        if not question or not correct_answer:
            return None

        correction = {
            "id": str(uuid.uuid4()),
            "question": question,
            "wrong_answer": wrong_answer,
            "correct_answer": correct_answer,
            "verified": False,
            "created_at": datetime.now().isoformat()
        }

        self.corrections.append(correction)
        self.save_data()

        return correction

    def search_correction(self, question):
        question = question.strip().casefold()

        for item in reversed(self.corrections):
            if item["question"].casefold() == question:
                return item

        return None

    def verify_correction(self, correction_id):
        for item in self.corrections:
            if item["id"] == correction_id:
                item["verified"] = True
                self.save_data()
                return True

        return False

    def get_verified_corrections(self):
        return [
            item for item in self.corrections
            if item.get("verified") is True
        ]

    def get_all(self):
        return self.corrections.copy()

    def delete_correction(self, correction_id):
        old_count = len(self.corrections)

        self.corrections = [
            item for item in self.corrections
            if item["id"] != correction_id
        ]

        if len(self.corrections) == old_count:
            return False

        self.save_data()
        return True

    def count(self):
        return len(self.corrections)
