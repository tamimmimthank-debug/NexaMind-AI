from datetime import datetime
from nexamind_memory import NexaMindMemory


class NexaMindConversation:

    def __init__(self, memory_path="data/nexamind_memory.json",
                 max_history=20):

        self.memory = NexaMindMemory(memory_path)
        self.max_history = max(2, max_history)
        self.history = []

    def add_message(self, role, content):

        if role not in ("user", "assistant"):
            return False

        if not isinstance(content, str) or not content.strip():
            return False

        message = {
            "role": role,
            "content": content.strip(),
            "timestamp": datetime.now().isoformat()
        }

        self.history.append(message)
        self.history = self.history[-self.max_history:]

        return True

    def get_history(self):
        return list(self.history)

    def clear_history(self):
        self.history = []
        return True

    def remember(self, content, category="conversation"):
        return self.memory.add_memory(content, category)

    def search_memory(self, keyword):
        return self.memory.search_memory(keyword)

    def build_context(self):

        context = []

        memories = self.memory.get_memories()

        if memories:
            context.append("Relevant memories:")

            for item in memories[-10:]:
                context.append(
                    "- " + item["content"]
                )

        context.append("\nRecent conversation:")

        for message in self.history:
            context.append(
                message["role"] + ": " + message["content"]
            )

        return "\n".join(context)
