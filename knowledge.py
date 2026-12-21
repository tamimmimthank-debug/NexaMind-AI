
import json
from pathlib import Path
from datetime import datetime


class NexaMindKnowledge:

    def __init__(self):
        self.data_dir = Path(__file__).resolve().parent / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.file_path = self.data_dir / "knowledge.json"
        self.knowledge = self.load()

    def load(self):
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
                and isinstance(item.get("topic"), str)
                and isinstance(item.get("information"), str)
            ]

        except (json.JSONDecodeError, OSError):
            return []

    def save(self):
        temporary = self.file_path.with_suffix(".tmp")

        with temporary.open("w", encoding="utf-8") as file:
            json.dump(
                self.knowledge,
                file,
                ensure_ascii=False,
                indent=2
            )

        temporary.replace(self.file_path)
        return True

    def add(self, topic, information, source="internal"):
        topic = str(topic).strip()
        information = str(information).strip()

        if not topic or not information:
            return False

        for item in self.knowledge:
            if item["topic"].casefold() == topic.casefold():
                item["information"] = information
                item["source"] = source
                item["updated_at"] = datetime.now().isoformat()
                return self.save()

        record = {
            "topic": topic,
            "information": information,
            "source": source,
            "created_at": datetime.now().isoformat()
        }

        self.knowledge.append(record)
        return self.save()

    def search(self, keyword):
        keyword = str(keyword).strip().casefold()

        if not keyword:
            return []

        results = []

        for item in self.knowledge:
            topic = item.get("topic", "").casefold()
            information = item.get("information", "").casefold()

            if keyword in topic or keyword in information:
                results.append(item)

        return results

    def get_topic(self, topic):
        topic = str(topic).strip().casefold()

        return [
            item for item in self.knowledge
            if item.get("topic", "").casefold() == topic
        ]

    def get_all(self):
        return [dict(item) for item in self.knowledge]

    def update(self, index, information):
        if not isinstance(index, int):
            return False

        if index < 0 or index >= len(self.knowledge):
            return False

        information = str(information).strip()

        if not information:
            return False

        self.knowledge[index]["information"] = information
        self.knowledge[index]["updated_at"] = datetime.now().isoformat()

        return self.save()

    def delete(self, index):
        if not isinstance(index, int):
            return False

        if index < 0 or index >= len(self.knowledge):
            return False

        self.knowledge.pop(index)
        return self.save()

    def count(self):
        return len(self.knowledge)
