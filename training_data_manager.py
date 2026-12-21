
import json
import uuid
from pathlib import Path
from datetime import datetime


class NexaMindTrainingDataManager:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "training_dataset.json"
        self.dataset = self.load_data()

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
                self.dataset,
                file,
                ensure_ascii=False,
                indent=4
            )

    def add_sample(self, prompt, response):
        if not isinstance(prompt, str) or not prompt.strip():
            return False

        if not isinstance(response, str) or not response.strip():
            return False

        sample = {
            "id": str(uuid.uuid4()),
            "prompt": prompt.strip(),
            "response": response.strip(),
            "approved": False,
            "created_at": datetime.now().isoformat()
        }

        self.dataset.append(sample)
        self.save_data()

        return sample

    def approve_sample(self, sample_id):
        for sample in self.dataset:
            if sample["id"] == sample_id:
                sample["approved"] = True
                self.save_data()
                return True

        return False

    def get_approved_samples(self):
        return [
            sample for sample in self.dataset
            if sample.get("approved") is True
        ]

    def get_pending_samples(self):
        return [
            sample for sample in self.dataset
            if sample.get("approved") is False
        ]

    def search_samples(self, keyword):
        if not isinstance(keyword, str) or not keyword.strip():
            return []

        keyword = keyword.casefold()

        return [
            sample for sample in self.dataset
            if keyword in sample["prompt"].casefold()
            or keyword in sample["response"].casefold()
        ]

    def delete_sample(self, sample_id):
        old_count = len(self.dataset)

        self.dataset = [
            sample for sample in self.dataset
            if sample["id"] != sample_id
        ]

        if len(self.dataset) == old_count:
            return False

        self.save_data()
        return True

    def export_approved_dataset(self, output_path=None):
        approved = self.get_approved_samples()

        path = Path(
            output_path or self.data_dir / "approved_dataset.json"
        )

        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as file:
            json.dump(
                approved,
                file,
                ensure_ascii=False,
                indent=4
            )

        return str(path)

    def statistics(self):
        return {
            "total_samples": len(self.dataset),
            "approved_samples": len(self.get_approved_samples()),
            "pending_samples": len(self.get_pending_samples())
        }
