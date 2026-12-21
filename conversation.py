
"""
NexaMind AI
Conversation Management Engine
Version 0.1.0
"""

from datetime import datetime


class NexaMindConversation:

    def __init__(self, max_history=100):

        self.max_history = max_history
        self.history = []
        self.session_id = datetime.now().strftime(
            "%Y%m%d%H%M%S"
        )

    def add_message(self, role, message):

        if role not in ["user", "assistant"]:
            return False

        if not isinstance(message, str):
            return False

        message = message.strip()

        if not message:
            return False

        record = {
            "role": role,
            "message": message,
            "timestamp": datetime.now().isoformat()
        }

        self.history.append(record)

        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]

        return True

    def add_user_message(self, message):

        return self.add_message("user", message)

    def add_ai_message(self, message):

        return self.add_message("assistant", message)

    def get_history(self):

        return list(self.history)

    def get_recent_history(self, limit=10):

        if not isinstance(limit, int) or limit < 0:
            return []

        return self.history[-limit:] if limit else []

    def get_last_user_message(self):

        for item in reversed(self.history):

            if item["role"] == "user":
                return item["message"]

        return None

    def get_last_ai_message(self):

        for item in reversed(self.history):

            if item["role"] == "assistant":
                return item["message"]

        return None

    def clear_history(self):

        self.history.clear()

        return True

    def message_count(self):

        return len(self.history)

    def export_history(self):

        return {
            "session_id": self.session_id,
            "total_messages": len(self.history),
            "history": self.get_history()
        }
