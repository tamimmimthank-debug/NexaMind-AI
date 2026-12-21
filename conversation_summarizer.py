
class NexaMindConversationSummarizer:

    def summarize(self, messages, max_items=5):
        if not isinstance(messages, list):
            return []

        summaries = []

        for message in messages:
            if not isinstance(message, dict):
                continue

            role = message.get("role", "")
            content = message.get("content", "")

            if not isinstance(content, str):
                continue

            content = content.strip()

            if not content:
                continue

            summaries.append({
                "role": role,
                "content": self.shorten(content)
            })

        return summaries[-max_items:]

    def shorten(self, text, max_length=150):
        text = " ".join(text.split())

        if len(text) <= max_length:
            return text

        return text[:max_length - 3] + "..."

    def create_text_summary(self, messages, max_items=5):
        summaries = self.summarize(messages, max_items)

        if not summaries:
            return "এখনো কোনো কথোপকথন নেই।"

        lines = []

        for item in summaries:
            role = item["role"]

            if role == "user":
                name = "ব্যবহারকারী"
            elif role == "assistant":
                name = "NexaMind"
            else:
                name = "অন্যান্য"

            lines.append(
                f"{name}: {item['content']}"
            )

        return "\n".join(lines)

    def extract_user_messages(self, messages):
        if not isinstance(messages, list):
            return []

        return [
            item["content"]
            for item in messages
            if isinstance(item, dict)
            and item.get("role") == "user"
            and isinstance(item.get("content"), str)
        ]

    def extract_assistant_messages(self, messages):
        if not isinstance(messages, list):
            return []

        return [
            item["content"]
            for item in messages
            if isinstance(item, dict)
            and item.get("role") == "assistant"
            and isinstance(item.get("content"), str)
        ]
