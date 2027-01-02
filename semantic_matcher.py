
import re
from difflib import SequenceMatcher


class NexaMindSemanticMatcher:

    def normalize(self, text):

        if not isinstance(text, str):
            return ""

        text = text.casefold().strip()

        # Remove punctuation and normalize spaces
        text = re.sub(
            r"[^\w\s]",
            " ",
            text,
            flags=re.UNICODE
        )

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _character_similarity(self, first, second):

        return SequenceMatcher(
            None,
            first,
            second
        ).ratio()

    def _word_similarity(self, first, second):

        first_words = set(first.split())
        second_words = set(second.split())

        if not first_words or not second_words:
            return 0.0

        common = first_words & second_words
        total = first_words | second_words

        return len(common) / len(total)

    def similarity(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return 0.0

        if first == second:
            return 1.0

        character_score = self._character_similarity(
            first,
            second
        )

        word_score = self._word_similarity(
            first,
            second
        )

        combined_score = (
            character_score * 0.70
            + word_score * 0.30
        )

        return round(
            min(1.0, max(0.0, combined_score)),
            3
        )

    def compare(self, first, second):

        score = self.similarity(first, second)

        return {
            "similarity": score,
            "is_similar": score >= 0.75
        }

    def find_best_match(self, query, candidates):

        if not isinstance(query, str) or not query.strip():
            return None

        if not isinstance(candidates, list):
            return None

        best_match = None
        best_score = 0.0

        for candidate in candidates:

            if not isinstance(candidate, str):
                continue

            score = self.similarity(
                query,
                candidate
            )

            if score > best_score:
                best_score = score
                best_match = candidate

        if best_match is None:
            return None

        return {
            "text": best_match,
            "similarity": best_score
        }

    def find_matches(
        self,
        query,
        candidates,
        threshold=0.5
    ):

        if not isinstance(query, str) or not query.strip():
            return []

        if not isinstance(candidates, list):
            return []

        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            return []

        if not 0 <= threshold <= 1:
            return []

        results = []

        for candidate in candidates:

            if not isinstance(candidate, str):
                continue

            score = self.similarity(
                query,
                candidate
            )

            if score >= threshold:

                results.append({
                    "text": candidate,
                    "similarity": score
                })

        return sorted(
            results,
            key=lambda item: item["similarity"],
            reverse=True
        )
