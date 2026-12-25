from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)
from nexamind_followup_engine import NexaMindFollowUpEngine
from nexamind_intent_context_engine import (
    NexaMindIntentContextEngine
)
from nexamind_reasoning_engine import NexaMindReasoningEngine
from nexamind_reasoning_quality_engine import (
    NexaMindReasoningQualityEngine
)
from nexamind_decision_engine import NexaMindDecisionEngine
from nexamind_decision_quality_engine import (
    NexaMindDecisionQualityEngine
)
from nexamind_decision_language_engine import (
    NexaMindDecisionLanguageEngine
)
from nexamind_decision_memory_integration import (
    NexaMindDecisionMemoryIntegration
)


class NexaMindContextAwareEngine:
    def __init__(
        self,
        neural_engine,
        max_context_messages=10,
        decision_memory_path="data/decision_memory.json"
    ):
        if not isinstance(
            neural_engine,
            NexaMindNeuralConversationEngine
        ):
            raise TypeError("Invalid neural conversation engine")

        self.engine = neural_engine
        self.max_context_messages = max(
            1, int(max_context_messages)
        )

        context_manager = self.engine.memory.context

        self.followup = NexaMindFollowUpEngine(context_manager)
        self.intent_context = NexaMindIntentContextEngine(
            context_manager
        )
        self.reasoning = NexaMindReasoningEngine(
            self.intent_context
        )
        self.reasoning_quality = NexaMindReasoningQualityEngine()

        self.decision = NexaMindDecisionEngine()
        self.decision_quality = NexaMindDecisionQualityEngine()
        self.decision_language = NexaMindDecisionLanguageEngine()

        self.decision_memory = NexaMindDecisionMemoryIntegration(
            memory_path=decision_memory_path
        )

        self.decision_conversation = (
            self.decision_memory.conversation
        )

        self.last_analysis = None
        self.last_reasoning = None
        self.last_quality = None
        self.last_decision = None
        self.last_decision_quality = None
        self.last_decision_language_analysis = None
        self.last_decision_conversation_result = None

    def analyze_message(self, message):
        self.last_analysis = self.intent_context.analyze(
            message,
            limit=self.max_context_messages
        )

        self.last_reasoning = self.reasoning.analyze(message)
        self.last_quality = self.reasoning_quality.evaluate(
            self.last_reasoning
        )

        self.last_decision_language_analysis = (
            self.decision_language.analyze(message)
        )

        return {
            "intent": self.last_analysis["intent"],
            "context": self.last_analysis["context"],
            "has_context": self.last_analysis["has_context"],
            "reasoning": self.last_reasoning,
            "reasoning_quality": self.last_quality,
            "decision_language": (
                self.last_decision_language_analysis
            )
        }

    def evaluate_decision(self, options):
        self.last_decision = self.decision.evaluate_options(
            options
        )

        self.last_decision_quality = (
            self.decision_quality.evaluate(self.last_decision)
        )

        return {
            "decision": self.last_decision,
            "decision_quality": self.last_decision_quality
        }

    def process_decision(self, message, evaluated_options=None):
        result = self.decision_memory.process(
            message,
            evaluated_options
        )

        self.last_decision_conversation_result = result
        return result

    def recall_decisions(self, keyword=None):
        return self.decision_memory.recall(keyword)

    def get_latest_decision(self):
        return self.decision_memory.get_latest()

    def decision_memory_status(self):
        return self.decision_memory.get_status()

    def _looks_like_option_comparison(self, message):
        text = message.lower()

        separators = (
            " নাকি ",
            " অথবা ",
            " বা ",
            " নাকি",
            " কিংবা ",
            " or ",
            " versus ",
            " vs "
        )

        return any(
            separator in text
            for separator in separators
        )

    def process(self, message):
        if not isinstance(message, str) or not message.strip():
            return ""

        analysis = self.analyze_message(message)

        waiting = self.decision_conversation.get_status().get(
            "waiting_for_details",
            False
        )

        is_decision_request = (
            analysis["decision_language"].get(
                "requires_decision",
                False
            )
            or self._looks_like_option_comparison(message)
        )

        if waiting or is_decision_request:
            decision_result = self.process_decision(message)
            return decision_result.get("message", "")

        intent = analysis["intent"]
        reasoning = analysis["reasoning"]
        quality = analysis["reasoning_quality"]

        result = self.followup.resolve(
            message,
            limit=self.max_context_messages
        )

        if (
            intent in ("question", "request")
            and result["is_follow_up"]
        ):
            resolved_message = result["resolved_message"]
        else:
            context = self.followup.get_previous_context(
                self.max_context_messages
            )

            previous_messages = [
                item["message"]
                for item in context
                if item.get("role") == "user"
                and item.get("message")
            ]

            if previous_messages:
                resolved_message = (
                    "Previous conversation:\n"
                    + "\n".join(previous_messages[-3:])
                    + "\nCurrent message:\n"
                    + message.strip()
                )
            else:
                resolved_message = message.strip()

        enhanced_message = (
            "Reasoning type: "
            + reasoning["reasoning_type"]
            + "\nReasoning guidance:\n"
            + "\n".join(reasoning["steps"])
            + "\nReasoning quality score: "
            + str(quality["score"])
            + "\nReasoning validation: "
            + str(quality["valid"])
            + "\nUser message:\n"
            + resolved_message
        )

        return self.engine.process(enhanced_message)

    def clear_history(self):
        self.last_analysis = None
        self.last_reasoning = None
        self.last_quality = None
        self.last_decision = None
        self.last_decision_quality = None
        self.last_decision_language_analysis = None
        self.last_decision_conversation_result = None

        self.decision_memory.reset()
        self.engine.clear_history()

    def remember(self, category, information):
        return self.engine.remember(category, information)

    def recall(self, keyword=None):
        return self.engine.recall(keyword)

    def memory_status(self):
        return self.engine.memory_status()
