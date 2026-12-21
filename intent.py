
import re


class NexaMindIntent:
    def __init__(self):
        self.patterns = {
            "greeting": [
                "হ্যালো", "আসসালামু আলাইকুম",
                "নমস্কার", "hello", "hi"
            ],
            "identity": [
                "তোমার নাম", "তুমি কে", "তোমাকে কী বলে"
            ],
            "capabilities": [
                "তুমি কী করতে পারো",
                "তোমার কাজ কী",
                "তোমার সক্ষমতা কী",
                "কী কী করতে পারো",
                "তুমি কী কী পারো"
            ],
            "thanks": [
                "ধন্যবাদ", "অনেক ধন্যবাদ",
                "thank you", "thanks"
            ],
            "goodbye": [
                "বিদায়", "আবার দেখা হবে", "bye", "goodbye"
            ],
            "help": [
                "সাহায্য করো", "সাহায্য চাই",
                "help me", "সাহায্য"
            ],
            "learning": [
                "শেখাও", "শিখতে চাই",
                "নতুন কিছু শেখাও", "learn"
            ]
        }

    def detect(self, message):
        if not isinstance(message, str) or not message.strip():
            return "empty"

        text = re.sub(r"\s+", " ", message.strip().lower())

        for intent, phrases in self.patterns.items():
            for phrase in phrases:
                if phrase.lower() in text:
                    return intent

        if (
            "?" in text
            or "？" in text
            or "কেন" in text
            or "কীভাবে" in text
            or "কেনো" in text
        ):
            return "question"

        if "কি" in text or "কী" in text:
            return "question"

        return "general"

    def get_supported_intents(self):
        return list(self.patterns.keys()) + [
            "empty", "question", "general"
        ]
