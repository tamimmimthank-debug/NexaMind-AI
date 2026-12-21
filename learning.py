
"""
NexaMind AI
Independent Learning Engine
Version 0.1.0
"""

import json
from pathlib import Path
from datetime import datetime


class NexaMindLearning:

    def __init__(self):

        base_dir = Path(__file__).resolve().parent

        self.data_dir = base_dir / "data"
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "learning.json"

        self.experiences = self.load()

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

        temporary = self.file_path.with_suffix(".tmp")

        with temporary.open(
            "w", encoding="utf-8"
        ) as file:

            json.dump(
                self.experiences,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary.replace(self.file_path)

    def learn(self, question, answer, source="user"):

        question = str(question).strip()
        answer = str(answer).strip()

        if not question or not answer:
            return False

        experience = {
            "question": question,
            "answer": answer,
            "source": source,
            "verified": False,
            "created_at": datetime.now().isoformat()
        }

        self.experiences.append(experience)
        self.save()

        return True

    def search(self, question):

        question = str(question).strip().lower()

        results = []

        for item in self.experiences:

            if item["question"].lower() == question:

                results.append(item)

        return results

    def verify(self, index, approved=False):

        if not isinstance(index, int):
            return False

        if index < 0 or index >= len(self.experiences):
            return False

        self.experiences[index]["verified"] = bool(approved)

        self.save()

        return True

    def get_verified_knowledge(self):

        return [
            item for item in self.experiences
            if item.get("verified") is True
        ]

    def total_learned(self):

        return len(self.experiences)
