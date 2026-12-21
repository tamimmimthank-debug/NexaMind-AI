
from intent import NexaMindIntent
from response_generator import NexaMindResponseGenerator
from context_manager import NexaMindContextManager
from personality import NexaMindPersonality
from question_analyzer import NexaMindQuestionAnalyzer


class NexaMindConversationEngine:
    def __init__(self):
        self.intent = NexaMindIntent()
        self.generator = NexaMindResponseGenerator()
        self.context = NexaMindContextManager()
        self.personality = NexaMindPersonality()
        self.analyzer = NexaMindQuestionAnalyzer()

    def process(self, message):
        if not isinstance(message, str) or not message.strip():
            return "কিছু একটা লিখে পাঠাও।"

        message = message.strip()

        self.context.add_message("user", message)
        analysis = self.analyzer.analyze(message)
        detected_intent = self.intent.detect(message)

        if detected_intent == "greeting":
            response = self.personality.greeting()
        elif detected_intent == "identity":
            response = self.personality.introduce()
        else:
            response = self.generator.generate(
                detected_intent,
                context=self.context.get_context()
            )

        self.context.add_message("assistant", response)

        return response

    def get_history(self, limit=20):
        return self.context.get_context(limit)

    def clear_history(self):
        self.context.clear_context()

    def get_last_analysis(self):
        last_message = self.context.get_last_message("user")
        if not last_message:
            return None
        return self.analyzer.analyze(last_message["message"])
