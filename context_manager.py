
from datetime import datetime


class NexaMindContextManager:
    def __init__(self, max_messages=50):
        self.max_messages = max_messages
        self.context = []
        self.current_topic = None
        self.user_name = None

    def add_message(self, role, message):
        if role not in ["user", "assistant", "system"]:
            raise ValueError("অবৈধ message role")

        if not isinstance(message, str) or not message.strip():
            return False

        entry = {
            "role": role,
            "message": message.strip(),
            "timestamp": datetime.now().isoformat(timespec="seconds")
        }

        self.context.append(entry)

        if len(self.context) > self.max_messages:
            self.context.pop(0)

        return True

    def get_context(self, limit=None):
        if limit is None:
            return list(self.context)
        return list(self.context[-max(0, int(limit)):])

    def get_last_message(self, role=None):
        for item in reversed(self.context):
            if role is None or item["role"] == role:
                return item
        return None

    def set_topic(self, topic):
        if not isinstance(topic, str) or not topic.strip():
            return False
        self.current_topic = topic.strip()
        return True

    def get_topic(self):
        return self.current_topic

    def set_user_name(self, name):
        if not isinstance(name, str) or not name.strip():
            return False
        self.user_name = name.strip()
        return True

    def get_user_name(self):
        return self.user_name

    def clear_context(self):
        self.context.clear()
        self.current_topic = None

    def message_count(self):
        return len(self.context)
