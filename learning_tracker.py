
import json
from pathlib import Path
from datetime import datetime


class NexaMindLearningTracker:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "learning_progress.json"
        self.progress = self.load_data()

    def load_data(self):
        if not self.file_path.exists():
            return {
                "total_questions": 0,
                "total_corrections": 0,
                "total_approved": 0,
                "activities": []
            }

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

                if isinstance(data, dict):
                    return data

        except (json.JSONDecodeError, OSError):
            pass

        return {
            "total_questions": 0,
            "total_corrections": 0,
            "total_approved": 0,
            "activities": []
        }

    def save_data(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(
                self.progress,
                file,
                ensure_ascii=False,
                indent=4
            )

    def record_question(self):
        self.progress["total_questions"] += 1
        self.add_activity("question")
        self.save_data()

    def record_correction(self):
        self.progress["total_corrections"] += 1
        self.add_activity("correction")
        self.save_data()

    def record_approval(self):
        self.progress["total_approved"] += 1
        self.add_activity("approved_knowledge")
        self.save_data()

    def add_activity(self, activity_type):
        self.progress["activities"].append({
            "type": activity_type,
            "created_at": datetime.now().isoformat()
        })

        self.progress["activities"] = (
            self.progress["activities"][-1000:]
        )

    def get_statistics(self):
        return {
            "total_questions": self.progress["total_questions"],
            "total_corrections": self.progress["total_corrections"],
            "total_approved": self.progress["total_approved"],
            "total_activities": len(self.progress["activities"])
        }

    def get_recent_activities(self, limit=10):
        if limit <= 0:
            return []

        return self.progress["activities"][-limit:]
