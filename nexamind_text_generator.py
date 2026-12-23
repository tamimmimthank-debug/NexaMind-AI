import torch

from nexamind_language_model import NexaMindLanguageModel
from tokenizer import NexaMindTokenizer


class NexaMindTextGenerator:

    def __init__(self, model, tokenizer):
        if not isinstance(tokenizer, NexaMindTokenizer):
            raise TypeError("Invalid tokenizer")

        if not isinstance(model, torch.nn.Module):
            raise TypeError("Invalid model")

        self.model = model
        self.tokenizer = tokenizer

        self.bos_token_id = 2
        self.eos_token_id = 3
        self.pad_token_id = 0

    def generate(
        self,
        prompt,
        max_new_tokens=50,
        temperature=1.0,
        top_k=None
    ):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")

        if temperature <= 0:
            raise ValueError("Temperature must be positive")

        if top_k is not None:
            if not isinstance(top_k, int) or top_k < 1:
                raise ValueError("top_k must be positive")

        device = next(self.model.parameters()).device

        prompt_ids = self.tokenizer.encode(prompt)

        if not prompt_ids:
            raise ValueError("Prompt contains no tokens")

        token_ids = [self.bos_token_id] + prompt_ids

        was_training = self.model.training
        self.model.eval()

        try:
            with torch.no_grad():

                for _ in range(max_new_tokens):

                    input_ids = torch.tensor(
                        [token_ids],
                        dtype=torch.long,
                        device=device
                    )

                    attention_mask = torch.ones_like(input_ids)

                    output = self.model(
                        input_ids,
                        attention_mask=attention_mask
                    )

                    logits = output[:, -1, :].squeeze(0)

                    logits = logits / temperature

                    # Prevent generating padding and BOS tokens.
                    logits[self.pad_token_id] = float("-inf")
                    logits[self.bos_token_id] = float("-inf")

                    if top_k is not None:
                        k = min(top_k, logits.numel())

                        values, _ = torch.topk(logits, k)

                        threshold = values[-1]

                        logits[logits < threshold] = float("-inf")

                    probabilities = torch.softmax(logits, dim=-1)

                    if not torch.isfinite(probabilities).all():
                        raise RuntimeError("Invalid generation probabilities")

                    next_token = torch.multinomial(
                        probabilities,
                        num_samples=1
                    ).item()

                    if next_token == self.eos_token_id:
                        break

                    token_ids.append(next_token)

        finally:
            self.model.train(was_training)

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=True
        )
