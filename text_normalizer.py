
import re
import unicodedata


class NexaMindTextNormalizer:

    def normalize(self, text):
        if not isinstance(text, str):
            return ""

        text = unicodedata.normalize("NFC", text)
        text = text.strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def normalize_for_search(self, text):
        text = self.normalize(text)
        return text.casefold()

    def remove_extra_punctuation(self, text):
        text = self.normalize(text)

        text = re.sub(r"([!?।,.])\1+", r"\1", text)

        return text

    def clean_text(self, text):
        text = self.normalize(text)
        text = self.remove_extra_punctuation(text)

        return text

    def get_words(self, text):
        text = self.normalize(text)

        if not text:
            return []

        return text.split()

    def word_count(self, text):
        return len(self.get_words(text))

    def is_empty(self, text):
        return not self.normalize(text)

    def compare_text(self, first, second):
        first = self.normalize_for_search(first)
        second = self.normalize_for_search(second)

        return first == second
