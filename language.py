
"""
NexaMind AI
Language Processing Engine
Version 0.1.0
"""

import re


class NexaMindLanguage:

    def __init__(self):
        self.language = "Bangla"
        self.supported_languages = [
            "Bangla",
            "English"
        ]

    def clean_text(self, text):

        if not isinstance(text, str):
            return ""

        text = text.strip()
        text = re.sub(r"\s+", " ", text)

        return text

    def detect_language(self, text):

        if not text:
            return "Unknown"

        if re.search(r"[\u0980-\u09FF]", text):
            return "Bangla"

        if re.search(r"[a-zA-Z]", text):
            return "English"

        return "Unknown"

    def split_sentences(self, text):

        text = self.clean_text(text)

        if not text:
            return []

        sentences = re.split(
            r"(?<=[.!?।])\s+",
            text
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def analyze(self, text):

        text = self.clean_text(text)

        return {
            "original_text": text,
            "language": self.detect_language(text),
            "word_count": len(text.split()),
            "sentences": self.split_sentences(text),
            "character_count": len(text)
        }

    def understand(self, text):

        result = self.analyze(text)

        if not result["original_text"]:
            return "কোনো ভাষাগত তথ্য পাওয়া যায়নি।"

        return result


if __name__ == "__main__":

    language = NexaMindLanguage()

    result = language.understand(
        "আমি NexaMind AI তৈরি করছি।"
    )

    print(result)
