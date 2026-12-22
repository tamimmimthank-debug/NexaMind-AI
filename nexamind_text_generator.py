import torch
import torch.nn.functional as F


class NexaMindTextGenerator:

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

        self.device = next(model.parameters()).device

    @torch.no_grad()
    def generate(
        self,
        prompt,
        max_new_tokens=30,
        temperature=1.0,
        top_k=20
    ):

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        self.model.eval()

        input_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=True
        )

        generated = torch.tensor(
            [input_ids],
            dtype=torch.long,
            device=self.device
        )

        for _ in range(max_new_tokens):

            context = generated[
                :, -self.model.max_seq_len:
            ]

            logits = self.model(context)

            next_token_logits = logits[0, -1, :]

            next_token_logits = (
                next_token_logits / temperature
            )

            k = min(top_k, next_token_logits.numel())

            values, indices = torch.topk(
                next_token_logits,
                k=k
            )

            filtered_logits = torch.full_like(
                next_token_logits,
                float("-inf")
            )

            filtered_logits[indices] = values

            probabilities = F.softmax(
                filtered_logits,
                dim=-1
            )

            next_token = torch.multinomial(
                probabilities,
                num_samples=1
            ).view(1, 1)

            generated = torch.cat(
                [generated, next_token],
                dim=1
            )

            if next_token.item() == self.tokenizer.vocab[
                self.tokenizer.EOS
            ]:
                break

        return self.tokenizer.decode(
            generated[0].tolist(),
            skip_special_tokens=True
        )
