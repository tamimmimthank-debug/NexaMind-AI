import os
import tempfile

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

    def process(self, message, evaluated_options=None):
        result = self.conversation.process(
            message,
            evaluated_options
        )

        if not result.get("success") or not result.get("ready"):
            return result

        decision_data = result.get("decision", {})

        if isinstance(decision_data, dict):
            selected = (
                decision_data.get("best_option")
                or decision_data.get("decision")
                or decision_data.get("selected_option")
            )
        else:
            selected = decision_data

        if isinstance(selected, dict):
            selected = selected.get("name")

        if isinstance(selected, str) and selected.strip():
            saved = self.memory.remember(
                self.conversation.pending_message or message,
                selected,
                evaluated_options
            )
            result["memory_saved"] = saved
        else:
            result["memory_saved"] = False

        return result

    def recall(self, keyword=None):
        return self.memory.recall(keyword)

    def get_status(self):
        return {
            "memory": self.memory.get_status(),
            "conversation": self.conversation.get_status()
        }

    def reset(self):
        return self.conversation.reset()
