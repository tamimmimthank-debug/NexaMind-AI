import re


class NexaMindBengaliSemanticEngine:

    def __init__(self):
        self.synonyms = {}
        self.phrases = {}

    def normalize(self, text):
        if not isinstance(text, str):
            return ""

        text = text.strip()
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
                item for item in cleaned if item != word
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

        related = self.phrases.get(phrase)

        if related is None:
            return None

        return related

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
