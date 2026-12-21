
import re
from difflib import SequenceMatcher


class NexaMindKnowledgeRetriever:

    def __init__(self, knowledge):
        self.knowledge = knowledge

    @staticmethod
    def normalize(text):
        text = str(text).lower().strip()
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)
        return re.sub(r"\s+", " ", text)

    def search(self, query, minimum_score=0.35, limit=5):

        if not isinstance(query, str) or not query.strip():
            return []

        try:
            minimum_score = float(minimum_score)
            limit = int(limit)
        except (TypeError, ValueError):
            return []

        if limit <= 0:
            return []

        query_text = self.normalize(query)

        if not query_text:
            return []

        results = []

        try:
            items = self.knowledge.get_all()
        except (AttributeError, TypeError):
            return []

        if not isinstance(items, list):
            return []

        query_words = set(query_text.split())

        for item in items:

            if not isinstance(item, dict):
                continue

            topic_original = item.get("topic", "")
            info_original = item.get("information", "")

            topic = self.normalize(topic_original)
            information = self.normalize(info_original)

            if not topic and not information:
                continue

            topic_score = SequenceMatcher(
                None, query_text, topic
            ).ratio()

            info_score = SequenceMatcher(
                None, query_text, information
            ).ratio()

            item_words = set(
                (topic + " " + information).split()
            )

            overlap = (
                len(query_words & item_words)
                / max(1, len(query_words))
            )

            score = max(
                topic_score,
                info_score,
                overlap
            )

            if score >= minimum_score:

                results.append({
                    "topic": topic_original,
                    "information": info_original,
                    "score": round(score, 3),
                    "source": item.get("source", "unknown")
                })

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:limit]

    def get_best_answer(self, query):

        results = self.search(query, limit=1)

        if not results:
            return None

        return results[0]
