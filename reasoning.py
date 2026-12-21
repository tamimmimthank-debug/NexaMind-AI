
"""
NexaMind AI
Reasoning and Logic Engine
Version 0.1.0
"""

import re
from difflib import SequenceMatcher


class NexaMindReasoning:

    def __init__(self):
        self.analysis_count = 0
        self.history = []

    def analyze(self, text):

        if not isinstance(text, str):
            return {
                "success": False,
                "message": "Invalid input"
            }

        text = text.strip()

        if not text:
            return {
                "success": False,
                "message": "Empty input"
            }

        self.analysis_count += 1

        result = {
            "success": True,
            "original": text,
            "words": self.extract_words(text),
            "word_count": len(text.split()),
            "question_type": self.detect_question(text),
            "intent": self.detect_intent(text),
            "similarity_group": None
        }

        self.history.append(result)

        return result

    def extract_words(self, text):

        return re.findall(
            r"[\w\u0980-\u09FF]+",
            text.lower()
        )

    def detect_question(self, text):

        text = text.lower()

        question_words = [
            "কেন", "কী", "কি", "কিভাবে",
            "কেমন", "কোথায়", "কখন",
            "কে", "কার", "how", "what",
            "why", "when", "where", "who"
        ]

        for word in question_words:

            if word in text:
                return "question"

        if "?" in text or "।" in text:
            return "possible_question"

        return "statement"

    def detect_intent(self, text):

        text = text.lower()

        if any(word in text for word in [
            "হ্যালো", "হাই", "আসসালামু আলাইকুম"
        ]):
            return "greeting"

        if any(word in text for word in [
            "ধন্যবাদ", "থ্যাংকস"
        ]):
            return "gratitude"

        if any(word in text for word in [
            "সাহায্য", "help", "সমাধান"
        ]):
            return "help_request"

        if any(word in text for word in [
            "কেন", "কিভাবে", "ব্যাখ্যা"
        ]):
            return "information_request"

        return "general_conversation"

    def compare(self, first, second):

        if not isinstance(first, str) or not isinstance(second, str):
            return 0.0

        return SequenceMatcher(
            None,
            first.lower().strip(),
            second.lower().strip()
        ).ratio()

    def find_similar(self, text, candidates):

        results = []

        for candidate in candidates:

            score = self.compare(text, candidate)

            results.append({
                "text": candidate,
                "similarity": round(score, 4)
            })

        return sorted(
            results,
            key=lambda item: item["similarity"],
            reverse=True
        )

    def get_analysis_count(self):

        return self.analysis_count
