
import re
from difflib import SequenceMatcher


class NexaMindSemanticMatcher:

    def normalize(self, text):
        if not isinstance(text, str):
            return ""

        text = text.casefold().strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def similarity(self, first, second):
        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return 0.0

        return SequenceMatcher(
            None,
            first,
            second
        ).ratio()

    def compare(self, first, second):
        score = self.similarity(first, second)

        return {
            "similarity": round(score, 3),
            "is_similar": score >= 0.75
        }

    def find_best_match(self, query, candidates):
        if not isinstance(candidates, list):
            return None

        best_match = None
        best_score = 0.0

        for candidate in candidates:
            if not isinstance(candidate, str):
                continue

            score = self.similarity(query, candidate)

            if score > best_score:
                best_score = score
                best_match = candidate

        if best_match is None:
            return None

        return {
            "text": best_match,
            "similarity": round(best_score, 3)
        }

    def find_matches(self, query, candidates, threshold=0.5):
        if not isinstance(candidates, list):
            return []

        results = []

        for candidate in candidates:
            if not isinstance(candidate, str):
                continue

            score = self.similarity(query, candidate)

            if score >= threshold:
                results.append({
                    "text": candidate,
                    "similarity": round(score, 3)
                })

        return sorted(
            results,
            key=lambda item: item["similarity"],
            reverse=True
        )
