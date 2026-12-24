from nexamind_neural_conversation_engine import (
    NexaMindNeuralConversationEngine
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

    def process(self, message):
        if not isinstance(message, str) or not message.strip():
            return ""

        context = self.engine.memory.context.get_context(
            limit=self.max_context_messages
        )

        recent_user_messages = [
            item["message"]
            for item in context
            if item.get("role") == "user"
        ]

        if recent_user_messages:
            previous_context = "\n".join(
                recent_user_messages[-3:]
            )
            enriched_message = (
                "Previous conversation:\n"
                + previous_context
                + "\nCurrent message:\n"
                + message.strip()
            )
        else:
            enriched_message = message.strip()

        return self.engine.process(enriched_message)

    def clear_history(self):
        self.engine.clear_history()

    def remember(self, category, information):
        return self.engine.remember(category, information)

    def recall(self, keyword=None):
        return self.engine.recall(keyword)

    def memory_status(self):
        return self.engine.memory_status()
