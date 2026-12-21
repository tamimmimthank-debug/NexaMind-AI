
import json
import uuid
from pathlib import Path
from datetime import datetime


class NexaMindCorrectionManager:

    def __init__(self):
        self.base_dir = Path(__file__).resolve().parent
        self.data_dir = self.base_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        self.file_path = self.data_dir / "corrections.json"
        self.corrections = self.load_data()

    def load_data(self):
        if not self.file_path.exists():
            return []

        try:
            with self.file_path.open("r", encoding="utf-8") as file:
                data = json.load(file)

            if not isinstance(data, list):
                return []

            return [
                item for item in data
                if isinstance(item, dict)
            ]

        except (json.JSONDecodeError, OSError):
            return []

    def save_data(self):
        temporary = self.file_path.with_suffix(".tmp")

        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                self.corrections,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary.replace(self.file_path)

    def add_correction(
        self,
        question,
        wrong_answer,
        correct_answer
    ):
        if not all(
            isinstance(value, str)
            for value in (question, wrong_answer, correct_answer)
        ):
            return None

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

        return correction.copy()

    def search_correction(self, question):
        if not isinstance(question, str):
            return None

        question = question.strip().casefold()

        if not question:
            return None

        for item in reversed(self.corrections):
            saved_question = item.get("question", "")

            if isinstance(saved_question, str):
                if saved_question.strip().casefold() == question:
                    return item.copy()

        return None

    def verify_correction(self, correction_id):
        for item in self.corrections:
            if item.get("id") == correction_id:
                item["verified"] = True
                item["verified_at"] = datetime.now().isoformat()
                self.save_data()
                return True

        return False

    def get_verified_corrections(self):
        return [
            item.copy()
            for item in self.corrections
            if item.get("verified") is True
        ]

    def get_all(self):
        return [item.copy() for item in self.corrections]

    def delete_correction(self, correction_id):
        old_count = len(self.corrections)

        self.corrections = [
            item for item in self.corrections
            if item.get("id") != correction_id
        ]

        if len(self.corrections) == old_count:
            return False

        self.save_data()
        return True

    def count(self):
        return len(self.corrections)
