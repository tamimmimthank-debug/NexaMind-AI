
from nexamind_text_generator import NexaMindTextGenerator
from conversation import NexaMindConversation
from nexamind_conversation_memory import NexaMindConversationMemory


class NexaMindNeuralConversationEngine:

    def __init__(
        self,
        model,
        tokenizer,
        max_history=100,
        max_new_tokens=40,
        temperature=0.8,
        top_k=20,
        memory_file=None
    ):
        self.generator = NexaMindTextGenerator(
            model, tokenizer
        )

        self.model = model
        self.tokenizer = tokenizer

        self.conversation = NexaMindConversation(
            max_history=max_history
        )

        self.memory = NexaMindConversationMemory(
            memory_file=memory_file
        )

        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k

    def _get_memory_context(self):
        saved_memories = self.memory.recall()

        if not isinstance(saved_memories, list):
            return []

        valid_memories = []

        for item in saved_memories:
            if not isinstance(item, dict):
                continue

            category = item.get("category")
            information = item.get("information")

            if (
                isinstance(category, str)
                and isinstance(information, str)
                and category.strip()
                and information.strip()
            ):
                valid_memories.append(
                    category.strip() + ": " + information.strip()
                )

        return valid_memories[-5:]

    def _build_prompt(self, history, memories):
        memory_context = ""

        if memories:
            memory_context = (
                "Relevant memories:\n"
                + "\n".join(memories)
                + "\n"
            )

        conversation_text = "\n".join(
            (
                "User: " + item["message"]
                if item["role"] == "user"
                else "NexaMind: " + item["message"]
            )
            for item in history
        )

        return (
            memory_context
            + conversation_text
            + "\nNexaMind:"
        )

    def process(self, message):

        if not isinstance(message, str) or not message.strip():
            return "কিছু একটা লিখে পাঠাও।"

        message = message.strip()

        max_seq_len = getattr(
            self.model,
            "max_seq_len",
            None
        )

        if (
            not isinstance(max_seq_len, int)
            or max_seq_len < 4
        ):
            return "মডেলের sequence length সঠিক নয়।"

        self.conversation.add_user_message(message)
        self.memory.add_message("user", message)

        history = self.conversation.get_recent_history(8)
        memories = self._get_memory_context()

        prompt = ""
        available_tokens = 0

        while history:

            prompt = self._build_prompt(
                history,
                memories
            )

            prompt_length = len(
                self.tokenizer.encode(
                    prompt,
                    add_special_tokens=False
                )
            )

            available_tokens = (
                max_seq_len - prompt_length - 2
            )

            if available_tokens > 0:
                break

            if memories:
                memories = memories[1:]
                continue

            if len(history) > 1:
                history = history[1:]
                continue

            break

        if available_tokens <= 0:
            return (
                "এই বার্তাটি মডেলের সীমার চেয়ে বড়। "
                "আরও ছোট করে লিখে পাঠাও।"
            )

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
            response = (
                "আমি এখনো এই প্রশ্নের উত্তর তৈরি করতে পারছি না।"
            )

        self.conversation.add_ai_message(response)
        self.memory.add_message("assistant", response)

        return response

    def remember(self, category, information):
        return self.memory.remember(
            category,
            information
        )

    def recall(self, keyword=None):
        return self.memory.recall(keyword)

    def get_history(self):
        return self.conversation.get_history()

    def clear_history(self):
        self.conversation.clear_history()
        self.memory.clear_context()
        return True

    def message_count(self):
        return self.conversation.message_count()

    def memory_status(self):
        return self.memory.get_status()
