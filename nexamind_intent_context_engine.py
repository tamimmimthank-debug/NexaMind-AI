import re


class NexaMindIntentContextEngine:
    INTENT_PATTERNS = {
        "greeting": [
            "হ্যালো", "হাই", "আসসালামু আলাইকুম",
            "সালাম", "কেমন আছ"
        ],
        "request": [
            "দাও", "বল", "বলো", "করো",
            "দেখাও", "ব্যাখ্যা করো",
            "সাহায্য করো"
        ],
        "gratitude": [
            "ধন্যবাদ", "অনেক ধন্যবাদ", "থ্যাংকস"
        ],
        "goodbye": [
            "বিদায়", "আল্লাহ হাফেজ", "আবার দেখা হবে"
        ],
        "question": [
            "কী", "কি", "কেন", "কখন", "কোথায়",
            "কোথায়", "কে", "কিভাবে", "কীভাবে"
        ]
    }

    def __init__(self, context_manager):
        if not hasattr(context_manager, "get_context"):
            raise TypeError("Invalid context manager")

        self.context_manager = context_manager

    def detect_intent(self, message):
        if not isinstance(message, str) or not message.strip():
            return "unknown"

        text = message.strip().lower()

        words = re.findall(
            r'[\w]+',
            text,
            flags=re.UNICODE
        )

        for intent in [
            "greeting",
            "request",
            "gratitude",
            "goodbye"
        ]:
            for pattern in self.INTENT_PATTERNS[intent]:
                if pattern in text:
                    return intent

        question_words = set(
            self.INTENT_PATTERNS["question"]
        )

        if any(word in question_words for word in words):
            return "question"

        if "?" in text or "？" in text:
            return "question"

        return "general"

    def get_context(self, limit=5):
        limit = max(1, int(limit))
        return self.context_manager.get_context(limit=limit)

    def analyze(self, message, limit=5):
        if not isinstance(message, str) or not message.strip():
            return {
                "intent": "unknown",
                "message": "",
                "context": [],
                "has_context": False
            }

        context = self.get_context(limit)

        return {
            "intent": self.detect_intent(message),
            "message": message.strip(),
            "context": context,
            "has_context": bool(context)
        }
