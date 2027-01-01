
import math
import torch

from nexamind_tokenizer import NexaMindTokenizer


class NexaMindTextGenerator:

    def __init__(self, model, tokenizer):

        if not isinstance(tokenizer, NexaMindTokenizer):
            raise TypeError("Invalid tokenizer")

        if not isinstance(model, torch.nn.Module):
            raise TypeError("Invalid model")

        self.model = model
        self.tokenizer = tokenizer

        self.bos_token_id = tokenizer.vocab[tokenizer.BOS]
        self.eos_token_id = tokenizer.vocab[tokenizer.EOS]
        self.pad_token_id = tokenizer.vocab[tokenizer.PAD]

    def generate(
        self,
        prompt,
        max_new_tokens=50,
        temperature=1.0,
        top_k=None,
        repetition_penalty=1.2,
        no_repeat_ngram_size=2
    ):

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty")

        if (
            not isinstance(max_new_tokens, int)
            or isinstance(max_new_tokens, bool)
            or max_new_tokens < 1
        ):
            raise ValueError("max_new_tokens must be positive")

        if (
            not isinstance(temperature, (int, float))
            or isinstance(temperature, bool)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("Temperature must be positive and finite")

        if top_k is not None and (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise ValueError("top_k must be positive")

        if (
            not isinstance(repetition_penalty, (int, float))
            or isinstance(repetition_penalty, bool)
            or not math.isfinite(repetition_penalty)
            or repetition_penalty < 1
        ):
            raise ValueError("Invalid repetition_penalty")

        if (
            not isinstance(no_repeat_ngram_size, int)
            or isinstance(no_repeat_ngram_size, bool)
            or no_repeat_ngram_size < 0
        ):
            raise ValueError("Invalid no_repeat_ngram_size")

        device = next(self.model.parameters()).device

        prompt_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=False
        )

        if not prompt_ids:
            raise ValueError("Prompt contains no tokens")

        token_ids = [self.bos_token_id] + prompt_ids

        max_seq_len = getattr(self.model, "max_seq_len", None)

        if not isinstance(max_seq_len, int) or max_seq_len < 1:
            raise ValueError("Model must define a valid max_seq_len")

        if len(token_ids) > max_seq_len:
            token_ids = (
                [self.bos_token_id]
                + token_ids[-(max_seq_len - 1):]
                if max_seq_len > 1
                else [self.bos_token_id]
            )

        was_training = self.model.training
        self.model.eval()

        try:
            with torch.no_grad():

                for _ in range(max_new_tokens):

                    context = token_ids[-max_seq_len:]

                    input_ids = torch.tensor(
                        [context],
                        dtype=torch.long,
                        device=device
                    )

                    output = self.model(input_ids)

                    if isinstance(output, dict):
                        output = output.get("logits")

                    if (
                        not torch.is_tensor(output)
                        or output.ndim != 3
                        or output.shape[-1] != self.model.vocab_size
                    ):
                        raise RuntimeError("Invalid model output")

                    logits = output[0, -1, :].float()
                    logits = logits / temperature

                    logits[self.pad_token_id] = float("-inf")
                    logits[self.bos_token_id] = float("-inf")

                    if repetition_penalty > 1.0:
                        for token_id in set(token_ids):
                            if logits[token_id] < 0:
                                logits[token_id] *= repetition_penalty
                            else:
                                logits[token_id] /= repetition_penalty

                    if no_repeat_ngram_size > 0:
                        n = no_repeat_ngram_size

                        if len(token_ids) >= n:
                            prefix = tuple(token_ids[-(n - 1):]) if n > 1 else ()

                            for index in range(len(token_ids) - n + 1):
                                previous = token_ids[index:index + n]

                                if n == 1 or tuple(previous[:-1]) == prefix:
                                    candidate = previous[-1]

                                    if candidate != self.eos_token_id:
                                        logits[candidate] = float("-inf")

                    if top_k is not None:
                        k = min(top_k, logits.numel())
                        values, _ = torch.topk(logits, k)
                        threshold = values[-1]
                        logits[logits < threshold] = float("-inf")

                    probabilities = torch.softmax(logits, dim=-1)

                    if (
                        not torch.isfinite(probabilities).all()
                        or probabilities.sum().item() <= 0
                    ):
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
