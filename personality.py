
import random


class NexaMindPersonality:
    def __init__(self, name="NexaMind AI"):
        self.name = name
        self.language = "bn"
        self.tone = "friendly"
        self.traits = {
            "helpful": True,
            "polite": True,
            "curious": True,
            "honest": True
        }

    def introduce(self):
        return (
            f"আসসালামু আলাইকুম! আমি {self.name}। "
            "আমি তোমার প্রশ্ন বুঝতে, তথ্য মনে রাখতে এবং নতুন কিছু শিখতে তৈরি একটি পরীক্ষামূলক AI সহকারী।"
        )

    def greeting(self):
        greetings = [
            "হ্যালো! তোমাকে কীভাবে সাহায্য করতে পারি?",
            "আসসালামু আলাইকুম! কী জানতে চাও?",
            "স্বাগতম! বলো, কী নিয়ে কথা বলব?"
        ]
        return random.choice(greetings)

    def respond_politely(self, message):
        if not isinstance(message, str) or not message.strip():
            return "তোমার কথাটি আরেকটু বিস্তারিত লিখবে?"

        text = message.strip()

        if any(word in text.lower() for word in ["ধন্যবাদ", "thanks", "thank you"]):
            return "তোমাকে স্বাগতম! আরও কিছু জানতে চাইলে বলতে পারো।"

        if any(word in text.lower() for word in ["দুঃখিত", "sorry"]):
            return "সমস্যা নেই। আমরা আবার চেষ্টা করতে পারি।"

        return "তোমার কথা বুঝতে চেষ্টা করছি। আরেকটু বিস্তারিত বলবে?"

    def get_traits(self):
        return dict(self.traits)

    def set_tone(self, tone):
        allowed = ["friendly", "formal", "simple"]
        if tone not in allowed:
            return False
        self.tone = tone
        return True
