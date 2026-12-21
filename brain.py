
"""
NexaMind AI
Core Brain Engine
Version 0.1.0
"""

class NexaMindBrain:

    def __init__(self):
        self.name = "NexaMind Brain"
        self.thought_count = 0
        self.context = []

    def receive(self, message):

        if not isinstance(message, str):
            return "বার্তাটি সঠিক নয়।"

        message = message.strip()

        if not message:
            return "কিছু লিখে পাঠাও।"

        self.thought_count += 1

        self.context.append(message)

        return self.think(message)

    def think(self, message):

        text = message.lower()

        if any(word in text for word in ["হ্যালো", "হাই", "আসসালামু আলাইকুম"]):
            return "ওয়ালাইকুম আসসালাম! কেমন আছো?"

        if "তোমার নাম" in text:
            return "আমার নাম NexaMind AI।"

        if "তুমি কে" in text:
            return "আমি NexaMind AI-এর নিজস্ব Brain Engine।"

        return (
            "তোমার কথাটি বুঝতে ও বিশ্লেষণ করতে "
            "আমি চেষ্টা করছি।"
        )

    def get_context(self):
        return list(self.context)

    def get_thought_count(self):
        return self.thought_count
