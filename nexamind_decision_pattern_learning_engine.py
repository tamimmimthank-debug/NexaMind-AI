import re
from collections import defaultdict


class NexaMindDecisionPatternLearningEngine:
    STOP_WORDS = {
        "আমি", "আমরা", "তুমি", "আপনি", "এটা", "ওটা",
        "কেন", "কিভাবে", "কোন", "কোনটা", "কি", "হবে",
        "হয়েছে", "হয়েছে", "জন্য", "এবং", "অথবা",
        "the", "a", "an", "is", "are", "was", "were",
        "to", "of", "in", "on", "for", "and", "or"
    }

    def __init__(self):
        self.total_analyses = 0
        self.last_patterns = []

    def _tokens(self, text):
        if not isinstance(text, str):
            return set()

        words = re.findall(
            r"[a-zA-Z0-9_]+|[\u0980-\u09FF]+",
            text.lower()
        )

        return {
            word for word in words
            if len(word) > 1 and word not in self.STOP_WORDS
        }

    def analyze(self, lessons, minimum_frequency=2):
        self.total_analyses += 1
        self.last_patterns = []

        if not isinstance(lessons, list):
            return []

        if not isinstance(minimum_frequency, int):
            return []

        if minimum_frequency < 2:
            return []

        groups = defaultdict(lambda: {
            "frequency": 0,
            "outcomes": defaultdict(int),
            "lessons": [],
            "decisions": []
        })

        for item in lessons:
            if not isinstance(item, dict):
                continue

            question = item.get("question", "")
            decision = item.get("decision", "")
            lesson = item.get("lesson", "")
            outcome = item.get("outcome", "")

            tokens = self._tokens(
                str(question) + " " +
                str(decision) + " " +
                str(lesson)
            )

            for token in tokens:
                group = groups[token]
                group["frequency"] += 1

                if outcome in {
                    "successful",
                    "unsuccessful",
                    "neutral"
                }:
                    group["outcomes"][outcome] += 1

                if lesson:
                    group["lessons"].append(str(lesson))

                if decision:
                    group["decisions"].append(str(decision))

        for keyword, group in groups.items():
            if group["frequency"] < minimum_frequency:
                continue

            self.last_patterns.append({
                "keyword": keyword,
                "frequency": group["frequency"],
                "outcomes": dict(group["outcomes"]),
                "lessons": group["lessons"][:5],
                "decisions": group["decisions"][:5]
            })

        self.last_patterns.sort(
            key=lambda item: (
                item["frequency"],
                item["keyword"]
            ),
            reverse=True
        )

        return list(self.last_patterns)

    def get_status(self):
        return {
            "total_analyses": self.total_analyses,
            "total_patterns": len(self.last_patterns),
            "engine_ready": True
        }

    def reset(self):
        self.total_analyses = 0
        self.last_patterns = []
        return True
