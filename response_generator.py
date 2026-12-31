
import random

from nexamind_inference_engine import NexaMindInferenceEngine


class NexaMindResponseGenerator:

    def __init__(self, name="NexaMind AI", inference_engine=None):
        self.name = name
        self.inference_engine = inference_engine
        self.last_generation_source = "fallback"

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
                "আমি প্রশ্নের উত্তর খুঁজতে, সংরক্ষিত তথ্য ব্যবহার করতে এবং কথোপকথনের প্রসঙ্গ মনে রাখতে সাহায্য করতে পারি।"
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

    def set_inference_engine(self, engine):

        if not isinstance(engine, NexaMindInferenceEngine):
            return False

        if not engine.is_loaded():
            return False

        self.inference_engine = engine
        return True

    def generate(self, intent, context=None):

        self.last_generation_source = "fallback"

        if (
            self.inference_engine is not None
            and self.inference_engine.is_loaded()
            and intent in ("question", "learning", "general")
        ):

            messages = []

            if isinstance(context, list):
                for item in context[-4:]:

                    if not isinstance(item, dict):
                        continue

                    message = item.get(
                        "message",
                        item.get("content", "")
                    )

                    if isinstance(message, str) and message.strip():
                        messages.append(message.strip())

            prompt = " ".join(messages)

            if not prompt.strip():
                prompt = "NexaMind AI"

            response = self.inference_engine.generate(
                prompt,
                max_new_tokens=40,
                temperature=0.8,
                top_k=5
            )

            if isinstance(response, str) and response.strip():
                self.last_generation_source = "transformer"
                return response.strip()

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

    def get_generation_source(self):
        return self.last_generation_source
