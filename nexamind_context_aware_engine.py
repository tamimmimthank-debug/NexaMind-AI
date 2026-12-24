from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
)
from nexamind_followup_engine import NexaMindFollowUpEngine


class NexaMindContextAwareEngine:
    def __init__(self, neural_engine, max_context_messages=10):
        if not isinstance(
            neural_engine,
            NexaMindNeuralConversationEngine
        ):
            raise TypeError("Invalid neural conversation engine")

        self.engine = neural_engine
        self.max_context_messages = max(1, int(max_context_messages))

        self.followup = NexaMindFollowUpEngine(
            self.engine.memory.context
        )

    def process(self, message):
        if not isinstance(message, str) or not message.strip():
            return ""

        result = self.followup.resolve(
            message,
            limit=self.max_context_messages
        )

        if result["is_follow_up"]:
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

        return self.engine.process(resolved_message)

    def clear_history(self):
        self.engine.clear_history()

    def remember(self, category, information):
        return self.engine.remember(category, information)

    def recall(self, keyword=None):
        return self.engine.recall(keyword)

    def memory_status(self):
        return self.engine.memory_status()
