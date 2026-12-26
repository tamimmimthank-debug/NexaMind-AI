import re


class NexaMindQuestionAnalyzer:

    def __init__(self):
        self.question_words = [
            "কি", "কী", "কেন", "কিভাবে", "কীভাবে",
            "কখন", "কোথায়", "কে", "কার", "কত", "কোন"
        ]

    def analyze(self, question):

        if not isinstance(question, str) or not question.strip():
            return {
                "valid": False,
                "type": "empty",
                "words": [],
                "word_count": 0,
                "language": "unknown"
            }

        text = question.strip()

        words = re.findall(
            r"\w+",
            text,
            flags=re.UNICODE
        )

        bangla_chars = len(
            re.findall(r"[\u0980-\u09FF]", text)
        )

        english_chars = len(
            re.findall(r"[a-zA-Z]", text)
        )

        if bangla_chars and english_chars:
            language = "mixed"
        elif bangla_chars:
            language = "bn"
        elif english_chars:
            language = "en"
        else:
            language = "unknown"

        question_tokens = [
            token.strip("।?!,.;:ঃ")
            for token in text.split()
        ]

        question_type = "general"

        if any(
            word in question_tokens
            for word in self.question_words
        ):
            question_type = "information"

        elif "?" in text or "？" in text:
            question_type = "question"

        return {
            "valid": True,
            "original_text": text,
            "type": question_type,
            "words": words,
            "word_count": len(words),
            "character_count": len(text),
            "language": language
        }

    def extract_keywords(self, question):

        if not isinstance(question, str):
            return []

        words = re.findall(
            r"\w+",
            question.lower(),
            flags=re.UNICODE
        )

        stop_words = {
            "আমি", "তুমি", "আমার", "তোমার",
            "একটা", "এবং", "কিন্তু", "হলো",
            "হয়", "কি", "কী", "the", "is",
            "a", "an"
        }

        return [
            word for word in words
            if word not in stop_words
        ]
