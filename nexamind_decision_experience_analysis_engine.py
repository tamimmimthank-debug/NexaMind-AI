import re
from collections import Counter


class NexaMindDecisionExperienceAnalysisEngine:
    VALID_OUTCOMES = {
        "successful",
        "unsuccessful",
        "neutral"
    }

    def __init__(self):
        self.total_analyses = 0
        self.last_analysis = None

    def _tokens(self, text):
        words = re.findall(
            r"[a-zA-Z0-9_]+|[\u0980-\u09FF]+",
            str(text).lower()
        )

        stop_words = {
            "আমি", "আমরা", "তুমি", "আপনি",
            "এটা", "ওটা", "কেন", "কিভাবে",
            "কি", "হবে", "জন্য", "এবং",
            "the", "is", "are", "to", "of",
            "and", "or", "for"
        }

        return [
            word for word in words
            if len(word) > 1 and word not in stop_words
        ]

    def analyze(self, lessons):
        if not isinstance(lessons, list):
            return {
                "success": False,
                "reason": "invalid_lessons"
            }

        valid_records = []

        for item in lessons:
            if not isinstance(item, dict):
                continue

            outcome = item.get("outcome")

            if outcome not in self.VALID_OUTCOMES:
                continue

            valid_records.append(item)

        total = len(valid_records)

        outcome_counts = Counter(
            item["outcome"]
            for item in valid_records
        )

        successful = outcome_counts["successful"]
        unsuccessful = outcome_counts["unsuccessful"]
        neutral = outcome_counts["neutral"]

        success_rate = (
            round(successful / total * 100, 2)
            if total else 0.0
        )

        decision_counts = Counter(
            item.get("decision", "").strip()
            for item in valid_records
            if isinstance(item.get("decision"), str)
            and item.get("decision", "").strip()
        )

        keyword_counts = Counter()

        for item in valid_records:
            text = (
                str(item.get("question", "")) + " " +
                str(item.get("decision", "")) + " " +
                str(item.get("lesson", ""))
            )

            keyword_counts.update(set(self._tokens(text)))

        summary = {
            "success": True,
            "total_experiences": total,
            "successful": successful,
            "unsuccessful": unsuccessful,
            "neutral": neutral,
            "success_rate": success_rate,
            "most_common_decisions": [
                {
                    "decision": decision,
                    "frequency": frequency
                }
                for decision, frequency in decision_counts.most_common(5)
            ],
            "frequent_keywords": [
                {
                    "keyword": keyword,
                    "frequency": frequency
                }
                for keyword, frequency in keyword_counts.most_common(10)
            ],
            "recent_lessons": [
                str(item.get("lesson", ""))
                for item in valid_records[-5:]
                if item.get("lesson")
            ]
        }

        self.total_analyses += 1
        self.last_analysis = summary

        return summary

    def get_summary(self):
        if self.last_analysis is None:
            return {
                "success": False,
                "reason": "analysis_not_available"
            }

        return dict(self.last_analysis)

    def get_status(self):
        return {
            "total_analyses": self.total_analyses,
            "analysis_available": self.last_analysis is not None,
            "engine_ready": True
        }

    def reset(self):
        self.total_analyses = 0
        self.last_analysis = None
        return True
