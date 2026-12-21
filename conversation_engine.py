
from intent import NexaMindIntent
from response_generator import NexaMindResponseGenerator
from context_manager import NexaMindContextManager
from personality import NexaMindPersonality
from question_analyzer import NexaMindQuestionAnalyzer
from knowledge import NexaMindKnowledge
from knowledge_retriever import NexaMindKnowledgeRetriever


class NexaMindConversationEngine:

    def __init__(self):
        self.intent = NexaMindIntent()
        self.generator = NexaMindResponseGenerator()
        self.context = NexaMindContextManager()
        self.personality = NexaMindPersonality()
        self.analyzer = NexaMindQuestionAnalyzer()

        self.knowledge = NexaMindKnowledge()
        self.retriever = NexaMindKnowledgeRetriever(self.knowledge)

        self.last_analysis = None

    def find_knowledge_answer(self, message):

        try:
            results = self.retriever.search(message, limit=1)

            if results:
                return results[0]["information"]

        except (AttributeError, TypeError, ValueError):
            pass

        keywords = self.analyzer.extract_keywords(message)
        matches = {}

        for keyword in keywords:
            try:
                results = self.knowledge.search(keyword)
            except (AttributeError, TypeError):
                continue

            for item in results:
                if not isinstance(item, dict):
                    continue

                topic = item.get("topic", "")
                information = item.get("information", "")

                if not information:
                    continue

                key = (topic, information)
                matches[key] = matches.get(key, 0) + 1

        if not matches:
            return None

        best = max(matches, key=matches.get)
        return best[1]

    def process(self, message):

        if not isinstance(message, str) or not message.strip():
            return "কিছু একটা লিখে পাঠাও।"

        message = message.strip()

        self.context.add_message("user", message)

        self.last_analysis = self.analyzer.analyze(message)
        detected_intent = self.intent.detect(message)

        if detected_intent == "greeting":
            response = self.personality.greeting()

        elif detected_intent == "identity":
            response = self.personality.introduce()

        elif detected_intent in ("question", "learning"):
            knowledge_answer = self.find_knowledge_answer(message)

            if knowledge_answer:
                response = knowledge_answer
            else:
                response = self.generator.generate(
                    detected_intent,
                    context=self.context.get_context()
                )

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
        self.last_analysis = None

    def get_last_analysis(self):
        return self.last_analysis
