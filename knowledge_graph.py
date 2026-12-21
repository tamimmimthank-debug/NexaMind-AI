
import json
from pathlib import Path
from datetime import datetime


class NexaMindKnowledgeGraph:

    def __init__(self):
        self.data_dir = Path("data")
        self.data_dir.mkdir(exist_ok=True)

        self.file_path = self.data_dir / "knowledge_graph.json"
        self.graph = self.load_data()

    def load_data(self):
        if not self.file_path.exists():
            return {
                "nodes": {},
                "relations": []
            }

        try:
            with open(self.file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

                if isinstance(data, dict):
                    return data

        except (json.JSONDecodeError, OSError):
            pass

        return {
            "nodes": {},
            "relations": []
        }

    def save_data(self):
        with open(self.file_path, "w", encoding="utf-8") as file:
            json.dump(
                self.graph,
                file,
                ensure_ascii=False,
                indent=4
            )

    def add_node(self, name, category="general"):
        if not isinstance(name, str) or not name.strip():
            return False

        name = name.strip()

        self.graph["nodes"][name] = {
            "name": name,
            "category": category,
            "created_at": datetime.now().isoformat()
        }

        self.save_data()
        return True

    def add_relation(self, source, relation, target):
        if not all(
            isinstance(value, str) and value.strip()
            for value in (source, relation, target)
        ):
            return False

        if source not in self.graph["nodes"]:
            self.add_node(source)

        if target not in self.graph["nodes"]:
            self.add_node(target)

        item = {
            "source": source,
            "relation": relation.strip(),
            "target": target,
            "created_at": datetime.now().isoformat()
        }

        if item not in self.graph["relations"]:
            self.graph["relations"].append(item)

        self.save_data()
        return True

    def get_node(self, name):
        return self.graph["nodes"].get(name)

    def get_relations(self, name):
        return [
            item for item in self.graph["relations"]
            if item["source"] == name or item["target"] == name
        ]

    def search_nodes(self, keyword):
        if not isinstance(keyword, str):
            return []

        keyword = keyword.casefold()

        return [
            node for name, node in self.graph["nodes"].items()
            if keyword in name.casefold()
        ]

    def delete_node(self, name):
        if name not in self.graph["nodes"]:
            return False

        del self.graph["nodes"][name]

        self.graph["relations"] = [
            item for item in self.graph["relations"]
            if item["source"] != name and item["target"] != name
        ]

        self.save_data()
        return True

    def statistics(self):
        return {
            "total_nodes": len(self.graph["nodes"]),
            "total_relations": len(self.graph["relations"])
        }
