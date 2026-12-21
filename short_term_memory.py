
from collections import deque
from datetime import datetime


class NexaMindShortTermMemory:

    def __init__(self, max_messages=30):
        self.max_messages = max_messages
        self.messages = deque(maxlen=max_messages)
        self.current_topic = None
        self.created_at = datetime.now().isoformat()

    def remember(self, role, content):
        if role not in ("user", "assistant", "system"):
            return False

        if not isinstance(content, str) or not content.strip():
            return False

        message = {
            "role": role,
            "content": content.strip(),
            "timestamp": datetime.now().isoformat()
        }

        self.messages.append(message)
        return True

    def get_recent(self, limit=10):
        if limit <= 0:
            return []

        return list(self.messages)[-limit:]

    def get_last_message(self):
        if not self.messages:
            return None

        return self.messages[-1]

    def set_topic(self, topic):
        if isinstance(topic, str) and topic.strip():
            self.current_topic = topic.strip()
            return True

        return False

    def get_topic(self):
        return self.current_topic

    def search_messages(self, keyword):
        if not isinstance(keyword, str) or not keyword.strip():
            return []

        keyword = keyword.casefold()

        return [
            message for message in self.messages
            if keyword in message["content"].casefold()
        ]

    def clear(self):
        self.messages.clear()
        self.current_topic = None

    def count(self):
        return len(self.messages)
