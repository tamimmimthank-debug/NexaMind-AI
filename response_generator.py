
import random


class NexaMindResponseGenerator:
    def __init__(self, name="NexaMind AI"):
        self.name = name

        self.responses = {
            "greeting": [
                "হ্যালো! কেমন আছো?",
                "আসসালামু আলাইকুম! কী নিয়ে কথা বলতে চাও?",
                "স্বাগতম! আমি তোমার কথা শুনছি।"
            ],
            "identity": [
                f"আমার নাম {self.name}। আমি একটি পরীক্ষামূলক নিজস্ব AI সহকারী।"
            ],
            "capabilities": [
                "আমি তোমার প্রশ্নের উত্তর খুঁজতে, সংরক্ষিত তথ্য ব্যবহার করতে, কথোপকথনের প্রসঙ্গ মনে রাখতে এবং তোমার দেওয়া সংশোধন যাচাই করে শেখার কাজে সাহায্য করতে পারি। তবে আমার বর্তমান জ্ঞান ও দক্ষতা সীমিত, তাই সব প্রশ্নের সঠিক উত্তর দিতে পারি না।"
            ],
            "thanks": [
                "তোমাকে স্বাগতম!",
                "সাহায্য করতে পেরে ভালো লাগল।"
            ],
            "goodbye": [
                "আবার কথা হবে! ভালো থেকো।",
                "বিদায়! তোমার দিনটি সুন্দর কাটুক।"
            ],
            "help": [
                "অবশ্যই! কী বিষয়ে সাহায্য প্রয়োজন, বলো।"
            ],
            "learning": [
                "চলো, নতুন কিছু শেখা শুরু করি। কোন বিষয় জানতে চাও?"
            ],
            "question": [
                "তোমার প্রশ্নটি বুঝতে চেষ্টা করছি। আরেকটু বিস্তারিত বলবে?"
            ],
            "general": [
                "তোমার কথাটি আরও একটু বিস্তারিত বলবে?",
                "আমি তোমার কথা শুনছি। বিষয়টি বুঝিয়ে বলো।"
            ],
            "empty": [
                "কিছু একটা লিখে পাঠাও।"
            ]
        }

    def generate(self, intent, context=None):
        options = self.responses.get(
            intent,
            self.responses["general"]
        )
        return random.choice(options)

    def add_response(self, intent, response):
        if not isinstance(intent, str) or not intent.strip():
            return False

        if not isinstance(response, str) or not response.strip():
            return False

        self.responses.setdefault(intent, []).append(
            response.strip()
        )
        return True

    def get_response_types(self):
        return list(self.responses.keys())
