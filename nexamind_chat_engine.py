from nexamind_conversation import NexaMindConversation
from nexamind_text_generator import NexaMindTextGenerator
from knowledge import NexaMindKnowledge
from knowledge_retriever import NexaMindKnowledgeRetriever


class NexaMindChatEngine:

    def __init__(
        self,
        model,
        tokenizer,
        memory_path="data/nexamind_memory.json",
        max_history=20,
        knowledge=None,
        semantic_engine=None,
        retrieval_minimum_score=0.35,
        retrieval_limit=3
    ):
        self.conversation = NexaMindConversation(
            memory_path=memory_path,
            max_history=max_history
        )

        self.generator = NexaMindTextGenerator(
            model,
            tokenizer
        )

        self.knowledge = (
            knowledge
            if knowledge is not None
            else NexaMindKnowledge()
        )

        self.retriever = NexaMindKnowledgeRetriever(
            self.knowledge,
            semantic_engine=semantic_engine
        )

        self.retrieval_minimum_score = retrieval_minimum_score
        self.retrieval_limit = retrieval_limit

    def _get_knowledge_context(self, query):

        results = self.retriever.search(
            query,
            minimum_score=self.retrieval_minimum_score,
            limit=self.retrieval_limit
        )

        if not results:
            return ""

        lines = ["Relevant knowledge:"]

        for item in results:
            topic = str(item.get("topic", "")).strip()
            information = str(
                item.get("information", "")
            ).strip()

            if topic and information:
                lines.append(
                    f"- {topic}: {information[:300]}"
                )

        return "\n".join(lines)

    def _fit_prompt(self, prompt, max_new_tokens):

        max_seq_len = getattr(
            self.generator.model,
            "max_seq_len",
            None
        )

        if not isinstance(max_seq_len, int):
            return prompt

        available = max_seq_len - max_new_tokens - 3

        if available < 1:
            raise ValueError(
                "max_new_tokens is too large for model context"
            )

        tokens = self.generator.tokenizer.tokenize(prompt)

        if len(tokens) > available:
            tokens = tokens[-available:]

            prompt = self.generator.tokenizer.decode(
                self.generator.tokenizer.encode(
                    " ".join(tokens),
                    add_special_tokens=False
                ),
                skip_special_tokens=True
            )

        return prompt

    def ask(self, message, max_new_tokens=40):

        if not isinstance(message, str) or not message.strip():
            raise ValueError("Message cannot be empty")

        if not self.conversation.add_message("user", message):
            raise ValueError("Could not save user message")

        conversation_context = self.conversation.build_context()

        knowledge_context = self._get_knowledge_context(message)

        sections = []

        if knowledge_context:
            sections.append(knowledge_context)

        sections.append(conversation_context)

        prompt = "\n\n".join(sections) + "\nassistant:"

        prompt = self._fit_prompt(
            prompt,
            max_new_tokens
        )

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
