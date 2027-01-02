from pathlib import Path

from intent import NexaMindIntent
from response_generator import NexaMindResponseGenerator
from context_manager import NexaMindContextManager
from personality import NexaMindPersonality
from question_analyzer import NexaMindQuestionAnalyzer
from knowledge import NexaMindKnowledge
from knowledge_retriever import NexaMindKnowledgeRetriever
from correction_manager import NexaMindCorrectionManager
from nexamind_inference_engine import NexaMindInferenceEngine
from nexamind_bengali_semantic_engine import (
    NexaMindBengaliSemanticEngine
)


class NexaMindConversationEngine:

    def __init__(self, inference_engine=None):

        self.intent = NexaMindIntent()
        self.generator = NexaMindResponseGenerator()
        self.context = NexaMindContextManager()
        self.personality = NexaMindPersonality()
        self.analyzer = NexaMindQuestionAnalyzer()

        self.knowledge = NexaMindKnowledge()

        base_dir = Path(__file__).resolve().parent
        semantic_memory_path = (
            base_dir / "data" / "bengali_semantic_memory.json"
        )

        self.semantic_engine = NexaMindBengaliSemanticEngine(
            file_path=str(semantic_memory_path)
        )

        self.retriever = NexaMindKnowledgeRetriever(
            self.knowledge,
            semantic_engine=self.semantic_engine
        )

        self.corrections = NexaMindCorrectionManager()
        self.inference_engine = inference_engine

        if (
            isinstance(inference_engine, NexaMindInferenceEngine)
            and inference_engine.is_loaded()
        ):
            self.generator.set_inference_engine(inference_engine)

        self.last_analysis = None

    def record_correction(
        self,
        question,
        wrong_answer,
        correct_answer
    ):
        return self.corrections.add_correction(
            question,
            wrong_answer,
            correct_answer
        )

    def verify_correction(self, correction_id):
        return self.corrections.verify_correction(correction_id)

    def get_pending_corrections(self):
        return [
            item for item in self.corrections.get_all()
            if item.get("verified") is False
        ]

    def find_verified_correction(self, message):

        if not isinstance(message, str):
            return None

        normalized = message.strip().casefold()

        if not normalized:
            return None

        for item in reversed(
            self.corrections.get_verified_corrections()
        ):
            question = item.get("question", "")

            if isinstance(question, str):
                if question.strip().casefold() == normalized:
                    return item.get("correct_answer")

        return None

    def find_knowledge_answer(self, message):

        try:
            results = self.retriever.search(
                message,
                limit=1
            )

            if results:
                return results[0]["information"]

        except (
            AttributeError,
            TypeError,
            ValueError,
            KeyError
        ):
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

        verified_answer = self.find_verified_correction(message)

        if verified_answer:
            response = verified_answer

        elif detected_intent == "greeting":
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

    def set_inference_engine(self, engine):

        if not isinstance(engine, NexaMindInferenceEngine):
            return False

        if not engine.is_loaded():
            return False

        if not self.generator.set_inference_engine(engine):
            return False

        self.inference_engine = engine

        return True
