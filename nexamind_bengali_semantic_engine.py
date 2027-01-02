
import json
import os
import re
import unicodedata
from difflib import SequenceMatcher


class NexaMindBengaliSemanticEngine:

    def __init__(
        self,
        file_path="data/bengali_semantic_memory.json"
    ):
        self.file_path = file_path
        self.synonyms = {}
        self.phrases = {}
        self.load()

    def normalize(self, text):

        if not isinstance(text, str):
            return ""

        text = unicodedata.normalize("NFC", text)
        text = text.casefold().strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def load(self):

        if not self.file_path:
            return True

        try:
            if not os.path.exists(self.file_path):
                return True

            with open(
                self.file_path,
                "r",
                encoding="utf-8"
            ) as file:
                data = json.load(file)

            if not isinstance(data, dict):
                return False

            synonyms = data.get("synonyms", {})
            phrases = data.get("phrases", {})

            if not isinstance(synonyms, dict):
                return False

            if not isinstance(phrases, dict):
                return False

            loaded_synonyms = {}
            loaded_phrases = {}

            for word, values in synonyms.items():

                word = self.normalize(word)

                if not word or not isinstance(values, list):
                    continue

                cleaned = [
                    self.normalize(item)
                    for item in values
                    if isinstance(item, str)
                ]

                cleaned = [
                    item for item in cleaned
                    if item and item != word
                ]

                loaded_synonyms[word] = list(
                    dict.fromkeys(cleaned)
                )

            for first, second in phrases.items():

                first = self.normalize(first)
                second = self.normalize(second)

                if first and second and first != second:
                    loaded_phrases[first] = second

            self.synonyms = loaded_synonyms
            self.phrases = loaded_phrases

            return True

        except (
            OSError,
            json.JSONDecodeError,
            TypeError,
            ValueError
        ):
            return False

    def save(self):

        if not self.file_path:
            return True

        temporary_path = self.file_path + ".tmp"

        try:
            directory = os.path.dirname(self.file_path)

            if directory:
                os.makedirs(directory, exist_ok=True)

            data = {
                "synonyms": self.synonyms,
                "phrases": self.phrases
            }

            with open(
                temporary_path,
                "w",
                encoding="utf-8"
            ) as file:
                json.dump(
                    data,
                    file,
                    ensure_ascii=False,
                    indent=2
                )

            os.replace(
                temporary_path,
                self.file_path
            )

            return True

        except OSError:

            try:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
            except OSError:
                pass

            return False

    def add_synonyms(self, words):

        if not isinstance(words, (list, tuple)):
            raise TypeError(
                "Words must be a list or tuple"
            )

        cleaned = []

        for word in words:

            word = self.normalize(word)

            if word and word not in cleaned:
                cleaned.append(word)

        if len(cleaned) < 2:
            return False

        previous = {
            key: list(values)
            for key, values in self.synonyms.items()
        }

        for word in cleaned:

            related = set(
                self.synonyms.get(word, [])
            )

            related.update(
                item for item in cleaned
                if item != word
            )

            self.synonyms[word] = sorted(related)

        if not self.save():
            self.synonyms = previous
            return False

        return True

    def add_phrase_pair(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return False

        if first == second:
            return False

        previous = dict(self.phrases)

        self.phrases[first] = second
        self.phrases[second] = first

        if not self.save():
            self.phrases = previous
            return False

        return True

    def get_synonyms(self, word):

        word = self.normalize(word)

        return list(
            self.synonyms.get(word, [])
        )

    def are_synonyms(self, first, second):

        first = self.normalize(first)
        second = self.normalize(second)

        if not first or not second:
            return False

        if first == second:
            return True

        return (
            second in self.synonyms.get(first, [])
        )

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
            None,
            first,
            second
        ).ratio()

        word_score = self._word_similarity(
            first,
            second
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
                phrase,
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
            ),
            "persistent_storage": bool(
                self.file_path
            ),
            "storage_file": self.file_path
        }

    def clear(self):

        previous_synonyms = {
            key: list(values)
            for key, values in self.synonyms.items()
        }

        previous_phrases = dict(self.phrases)

        self.synonyms.clear()
        self.phrases.clear()

        if not self.save():

            self.synonyms = previous_synonyms
            self.phrases = previous_phrases

            return False

        return True
