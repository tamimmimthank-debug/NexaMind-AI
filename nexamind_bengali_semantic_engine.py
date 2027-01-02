
import re
import unicodedata
from difflib import SequenceMatcher


class NexaMindBengaliSemanticEngine:

    def __init__(self):
        self.synonyms = {}
        self.phrases = {}

    def normalize(self, text):

        if not isinstance(text, str):
            return ""

        text = unicodedata.normalize("NFC", text)
        text = text.casefold().strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def add_synonyms(self, words):

        if not isinstance(words, (list, tuple)):
            raise TypeError("Words must be a list or tuple")

        cleaned = []

        for word in words:
            word = self.normalize(word)

            if word and word not in cleaned:
                cleaned.append(word)

        if len(cleaned) < 2:
            return False

        for word in cleaned:
            self.synonyms[word] = [
                item for item in cleaned
                if item != word
            ]

        return True

    def add_phrase_pair(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return False

        if first == second:
            return False

        self.phrases[first] = second
        self.phrases[second] = first

        return True

    def get_synonyms(self, word):

        word = self.normalize(word)

        return list(self.synonyms.get(word, []))

    def are_synonyms(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return False

        if first == second:
            return True

        return second in self.synonyms.get(first, [])

    def get_related_phrase(self, phrase):

        phrase = self.normalize(phrase)

        return self.phrases.get(phrase)

    def _word_similarity(self, first, second):

        first_words = set(first.split())
        second_words = set(second.split())

        if not first_words or not second_words:
            return 0.0

        common = first_words & second_words
        total = first_words | second_words

        return len(common) / len(total)

    def phrase_similarity(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return 0.0

        if first == second:
            return 1.0

        character_score = SequenceMatcher(
            None, first, second
        ).ratio()

        word_score = self._word_similarity(
            first, second
        )

        return round(
            character_score * 0.7
            + word_score * 0.3,
            3
        )

    def find_related_phrases(
        self,
        phrase,
        candidates,
        threshold=0.5
    ):

        if not isinstance(candidates, (list, tuple)):
            return []

        try:
            threshold = float(threshold)
        except (TypeError, ValueError):
            return []

        if not 0 <= threshold <= 1:
            return []

        phrase = self.normalize(phrase)

        if not phrase:
            return []

        results = []

        for candidate in candidates:

            if not isinstance(candidate, str):
                continue

            score = self.phrase_similarity(
                phrase, candidate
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

    def compare_meaning(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return {
                "related": False,
                "match_type": "empty"
            }

        if first == second:
            return {
                "related": True,
                "match_type": "exact"
            }

        if self.are_synonyms(first, second):
            return {
                "related": True,
                "match_type": "synonym"
            }

        if self.get_related_phrase(first) == second:
            return {
                "related": True,
                "match_type": "paraphrase"
            }

        return {
            "related": False,
            "match_type": "unknown"
        }

    def get_statistics(self):

        return {
            "synonym_groups": len(self.synonyms),
            "phrase_pairs": len(self.phrases) // 2,
            "total_synonym_entries": sum(
                len(values)
                for values in self.synonyms.values()
            )
        }

    def clear(self):

        self.synonyms.clear()
        self.phrases.clear()

        return True
