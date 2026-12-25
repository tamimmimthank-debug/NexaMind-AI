from nexamind_decision_memory_engine import (
    NexaMindDecisionMemoryEngine
)
from nexamind_decision_conversation_engine import (
    NexaMindDecisionConversationEngine
)


class NexaMindDecisionMemoryIntegration:
    def __init__(self, memory_path="data/decision_memory.json"):
        self.memory = NexaMindDecisionMemoryEngine(memory_path)
        self.conversation = NexaMindDecisionConversationEngine()
        self.last_memory_saved = False

    def process(self, message, evaluated_options=None):
        original_question = (
            self.conversation.pending_message or message
        )

        result = self.conversation.process(
            message,
            evaluated_options
        )

        self.last_memory_saved = False

        if not result.get("success") or not result.get("ready"):
            return result

        execution = result.get("execution", {})
        decision_data = execution.get("decision", {})

        selected = decision_data.get("decision")
        options = decision_data.get("options", [])

        if isinstance(selected, str) and selected.strip():
            saved = self.memory.remember(
                original_question,
                selected,
                options
            )
            result["memory_saved"] = saved
            self.last_memory_saved = saved
        else:
            result["memory_saved"] = False

        return result

    def recall(self, keyword=None):
        return self.memory.recall(keyword)

    def get_latest(self):
        return self.memory.get_latest()

    def get_status(self):
        return {
            "memory": self.memory.get_status(),
            "conversation": self.conversation.get_status(),
            "last_memory_saved": self.last_memory_saved
        }

    def reset(self):
        self.conversation.reset()
        self.last_memory_saved = False
        return True
