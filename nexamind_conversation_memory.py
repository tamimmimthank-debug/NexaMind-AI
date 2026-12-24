from context_manager import NexaMindContextManager
from memory import NexaMindMemory


class NexaMindConversationMemory:

    def __init__(
        self,
        max_context_messages=50,
        memory_file=None
    ):
        self.context = NexaMindContextManager(
            max_messages=max_context_messages
        )

        self.memory = NexaMindMemory(
            file_path=memory_file
        )

    def add_message(self, role, message):
        return self.context.add_message(
            role,
            message
        )

    def remember(self, category, information):
        return self.memory.remember(
            category,
            information
        )

    def recall(self, keyword=None):
        return self.memory.recall(keyword)

    def get_context(self, limit=None):
        return self.context.get_context(limit)

    def build_context(self, limit=10):
        messages = self.get_context(limit)

        return "\n".join(
            (
                "User: " + item["message"]
                if item["role"] == "user"
                else "NexaMind: " + item["message"]
            )
            for item in messages
        )

    def get_last_message(self, role=None):
        return self.context.get_last_message(role)

    def set_topic(self, topic):
        return self.context.set_topic(topic)

    def get_topic(self):
        return self.context.get_topic()

    def set_user_name(self, name):
        return self.context.set_user_name(name)

    def get_user_name(self):
        return self.context.get_user_name()

    def clear_context(self):
        self.context.clear_context()
        return True

    def message_count(self):
        return self.context.message_count()

    def memory_count(self):
        return self.memory.count()

    def get_status(self):
        return {
            "context_messages": self.message_count(),
            "permanent_memories": self.memory_count(),
            "current_topic": self.get_topic()
        }
