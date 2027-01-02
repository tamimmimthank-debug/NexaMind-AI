
import re
from difflib import SequenceMatcher

from semantic_matcher import NexaMindSemanticMatcher


class NexaMindKnowledgeRetriever:

    def __init__(
        self,
        knowledge,
        semantic_engine=None,
        semantic_matcher=None
    ):
        self.knowledge = knowledge
        self.semantic_engine = semantic_engine
        self.semantic_matcher = (
            semantic_matcher
            if semantic_matcher is not None
            else NexaMindSemanticMatcher()
        )

    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            return ""

        text = text.casefold().strip()
        text = re.sub(r"[^\w\s]", " ", text, flags=re.UNICODE)

        return re.sub(r"\s+", " ", text)

    def _get_query_variants(self, query):

        variants = [query]

        if self.semantic_engine is None:
            return variants

        words = query.split()

        for word in words:
            try:
                synonyms = self.semantic_engine.get_synonyms(word)
            except (AttributeError, TypeError):
                synonyms = []

            if isinstance(synonyms, list):
                variants.extend(synonyms)

        try:
            related = self.semantic_engine.get_related_phrase(query)
        except (AttributeError, TypeError):
            related = None

        if isinstance(related, str) and related.strip():
            variants.append(related)

        return list(dict.fromkeys(
            self.normalize(item)
            for item in variants
            if isinstance(item, str) and item.strip()
        ))

    def _similarity(self, first, second):

        try:
            return self.semantic_matcher.similarity(
                first,
                second
            )
        except (AttributeError, TypeError, ValueError):
            return SequenceMatcher(
                None,
                first,
                second
            ).ratio()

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

        if not 0 <= minimum_score <= 1:
            return []

        query_text = self.normalize(query)

        if not query_text:
            return []

        variants = self._get_query_variants(query_text)

        try:
            items = self.knowledge.get_all()
        except (AttributeError, TypeError):
            return []

        if not isinstance(items, list):
            return []

        results = []

        for item in items:

            if not isinstance(item, dict):
                continue

            topic_original = item.get("topic", "")
            info_original = item.get("information", "")

            topic = self.normalize(topic_original)
            information = self.normalize(info_original)

            if not topic and not information:
                continue

            best_score = 0.0

            for variant in variants:

                topic_score = self._similarity(
                    variant,
                    topic
                )

                info_score = self._similarity(
                    variant,
                    information
                )

                query_words = set(variant.split())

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

                best_score = max(best_score, score)

            if best_score >= minimum_score:

                results.append({
                    "topic": topic_original,
                    "information": info_original,
                    "score": round(best_score, 3),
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
