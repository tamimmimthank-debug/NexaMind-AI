from nexamind_conversation import NexaMindConversation
from nexamind_text_generator import NexaMindTextGenerator


class NexaMindChatEngine:

    def __init__(
        self,
        model,
        tokenizer,
        memory_path="data/nexamind_memory.json",
        max_history=20
    ):
        self.conversation = NexaMindConversation(
            memory_path=memory_path,
            max_history=max_history
        )

        self.generator = NexaMindTextGenerator(
            model,
            tokenizer
        )

    def ask(self, message, max_new_tokens=40):

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty")

        if not self.conversation.add_message("user", message):
            raise ValueError("Could not save user message")

        context = self.conversation.build_context()

        prompt = context + "\nassistant:"

        generated_text = self.generator.generate(
            prompt,
            max_new_tokens=max_new_tokens
        )

        if generated_text.startswith(prompt):
            response = generated_text[len(prompt):].strip()
        else:
            response = generated_text.strip()

        if not response:
            response = "আমি এখনো ভালো উত্তর তৈরি করতে শিখছি।"

        self.conversation.add_message(
            "assistant",
            response
        )

        return response

    def remember(self, content, category="general"):
        return self.conversation.remember(content, category)

    def get_history(self):
        return self.conversation.get_history()

    def clear_history(self):
        return self.conversation.clear_history()
