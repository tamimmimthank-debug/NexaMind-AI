from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)
from nexamind_followup_engine import NexaMindFollowUpEngine
from nexamind_intent_context_engine import (
    NexaMindIntentContextEngine
)
from nexamind_reasoning_engine import (
    NexaMindReasoningEngine
)


class NexaMindContextAwareEngine:
    def __init__(self, neural_engine, max_context_messages=10):
        if not isinstance(
            neural_engine,
            NexaMindNeuralConversationEngine
        ):
            raise TypeError("Invalid neural conversation engine")

        self.engine = neural_engine
        self.max_context_messages = max(1, int(max_context_messages))

        context_manager = self.engine.memory.context

        self.followup = NexaMindFollowUpEngine(
            context_manager
        )

        self.intent_context = NexaMindIntentContextEngine(
            context_manager
        )

        self.reasoning = NexaMindReasoningEngine(
            self.intent_context
        )

        self.last_analysis = None
        self.last_reasoning = None

    def analyze_message(self, message):
        self.last_analysis = self.intent_context.analyze(
            message,
            limit=self.max_context_messages
        )

        self.last_reasoning = self.reasoning.analyze(message)

        return {
            "intent": self.last_analysis["intent"],
            "context": self.last_analysis["context"],
            "has_context": self.last_analysis["has_context"],
            "reasoning": self.last_reasoning
        }

    def process(self, message):
        if not isinstance(message, str) or not message.strip():
            return ""

        analysis = self.analyze_message(message)

        intent = analysis["intent"]
        reasoning = analysis["reasoning"]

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

        reasoning_type = reasoning["reasoning_type"]
        reasoning_steps = "\n".join(reasoning["steps"])

        enhanced_message = (
            "Reasoning type: "
            + reasoning_type
            + "\nReasoning guidance:\n"
            + reasoning_steps
            + "\nUser message:\n"
            + resolved_message
        )

        return self.engine.process(enhanced_message)

    def clear_history(self):
        self.last_analysis = None
        self.last_reasoning = None
        self.engine.clear_history()

    def remember(self, category, information):
        return self.engine.remember(category, information)

    def recall(self, keyword=None):
        return self.engine.recall(keyword)

    def memory_status(self):
        return self.engine.memory_status()
