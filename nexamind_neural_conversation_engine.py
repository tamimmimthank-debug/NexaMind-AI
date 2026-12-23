from nexamind_text_generator import NexaMindTextGenerator
from conversation import NexaMindConversation


class NexaMindNeuralConversationEngine:

    def __init__(
        self,
        model,
        tokenizer,
        max_history=100,
        max_new_tokens=40,
        temperature=0.8,
        top_k=20
    ):
        self.generator = NexaMindTextGenerator(
            model,
            tokenizer
        )

        self.model = model
        self.tokenizer = tokenizer

        self.conversation = NexaMindConversation(
            max_history=max_history
        )

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k

    def process(self, message):

        if not isinstance(message, str) or not message.strip():
            return "কিছু একটা লিখে পাঠাও।"

        message = message.strip()

        self.conversation.add_user_message(message)

        history = self.conversation.get_recent_history(8)

        while history:

            prompt = "\n".join(
                (
                    "User: " + item["message"]
                    if item["role"] == "user"
                    else "NexaMind: " + item["message"]
                )
                for item in history
            )

            prompt += "\nNexaMind:"

            prompt_length = len(
                self.tokenizer.encode(
                    prompt,
                    add_special_tokens=False
                )
            )

            max_seq_len = self.model.max_seq_len

            available_tokens = (
                max_seq_len - prompt_length - 2
            )

            if available_tokens > 0:
                break

            history = history[1:]

        if not history or available_tokens <= 0:
            return "এই কথোপকথনটি প্রক্রিয়া করার জন্য অনেক বড়।"

        token_limit = min(
            self.max_new_tokens,
            available_tokens
        )

        output = self.generator.generate(
            prompt,
            max_new_tokens=token_limit,
            temperature=self.temperature,
            top_k=self.top_k
        )

        if output.startswith(prompt):
            response = output[len(prompt):].strip()
        else:
            response = output.strip()

        if not response:
            response = "আমি এখনো এই প্রশ্নের উত্তর তৈরি করতে পারছি না।"

        self.conversation.add_ai_message(response)

        return response

    def get_history(self):
        return self.conversation.get_history()

    def clear_history(self):
        return self.conversation.clear_history()

    def message_count(self):
        return self.conversation.message_count()
