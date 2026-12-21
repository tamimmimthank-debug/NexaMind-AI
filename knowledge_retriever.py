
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

        query_text = self.normalize(query)
        results = []

        items = self.knowledge.get_all()

        for item in items:
            topic = self.normalize(item.get("topic", ""))
            information = self.normalize(item.get("information", ""))

            topic_score = SequenceMatcher(None, query_text, topic).ratio()
            info_score = SequenceMatcher(None, query_text, information).ratio()

            query_words = set(query_text.split())
            item_words = set((topic + " " + information).split())
            overlap = len(query_words & item_words) / max(1, len(query_words))

            score = max(topic_score, info_score, overlap)

            if score >= minimum_score:
                results.append({
                    "topic": item.get("topic", ""),
                    "information": item.get("information", ""),
                    "score": round(score, 3),
                    "source": item.get("source", "unknown")
                })

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:max(1, int(limit))]

    def get_best_answer(self, query):
        results = self.search(query, limit=1)
        if not results:
            return None
        return results[0]
