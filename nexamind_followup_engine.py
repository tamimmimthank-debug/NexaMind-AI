class NexaMindFollowUpEngine:
    FOLLOW_UP_PATTERNS = [
        "কেন?",
        "কেন",
        "আরও বলো",
        "আরো বলো",
        "বিস্তারিত বলো",
        "সেটা কী?",
        "ওটা কী?",
        "তারপর?",
        "এরপর?",
        "কীভাবে?",
        "কোনটা?",
        "বলতে থাকো",
        "উদাহরণ দাও",
        "আর কিছু?"
    ]

    def __init__(self, context_manager):
        if not hasattr(context_manager, "get_context"):
            raise TypeError("Invalid context manager")

        self.context_manager = context_manager

    def is_follow_up(self, message):
        if not isinstance(message, str):
            return False

        text = message.strip().lower()

        if not text:
            return False

        return any(
            text == pattern.lower()
            for pattern in self.FOLLOW_UP_PATTERNS
        )

    def get_previous_context(self, limit=5):
        limit = max(1, int(limit))

        messages = self.context_manager.get_context(
            limit=limit
        )

        return messages

    def resolve(self, message, limit=5):
        if not isinstance(message, str) or not message.strip():
            return {
                "is_follow_up": False,
                "message": "",
                "context": [],
                "resolved_message": ""
            }

        follow_up = self.is_follow_up(message)

        context = (
            self.get_previous_context(limit)
            if follow_up
            else []
        )

        if follow_up and context:
            previous_messages = []

            for item in context:
                role = item.get("role", "unknown")
                content = item.get("message", "")

                if content:
                    previous_messages.append(
                        f"{role}: {content}"
                    )

            resolved_message = (
                "Previous conversation:\n"
                + "\n".join(previous_messages)
                + "\nFollow-up question:\n"
                + message.strip()
            )
        else:
            resolved_message = message.strip()

        return {
            "is_follow_up": follow_up,
            "message": message.strip(),
            "context": context,
            "resolved_message": resolved_message
        }
