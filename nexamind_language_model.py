import torch
import torch.nn as nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)


class NexaMindLanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=128,
        hidden_size=256,
        num_layers=2,
        dropout=0.1,
        pad_token_id=0
    ):
        super().__init__()

        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 4:
            raise ValueError("Invalid vocabulary size")

        if not isinstance(embedding_dim, int) or isinstance(embedding_dim, bool) or embedding_dim < 1:
            raise ValueError("Invalid embedding dimension")

        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size < 1:
            raise ValueError("Invalid hidden size")

        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers < 1:
            raise ValueError("Invalid number of layers")

        if not isinstance(dropout, (int, float)) or isinstance(dropout, bool) or not 0 <= dropout < 1:
            raise ValueError("Dropout must be between 0 and 1")

        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or not 0 <= pad_token_id < vocab_size:
            raise ValueError("Invalid padding token ID")

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout_rate = float(dropout)
        self.pad_token_id = pad_token_id

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_token_id
        )

        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False
        )

        self.dropout = nn.Dropout(dropout)

        self.output_layer = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(self, input_ids, attention_mask=None):

        if not isinstance(input_ids, torch.Tensor):
            raise TypeError("Input must be a Tensor")

        if input_ids.dtype != torch.long:
            raise TypeError("Input IDs must use torch.long")

        if input_ids.ndim != 2:
            raise ValueError("Input shape must be [batch, sequence]")

        if input_ids.shape[0] < 1 or input_ids.shape[1] < 1:
            raise ValueError("Input cannot be empty")

        if torch.any(input_ids < 0) or torch.any(input_ids >= self.vocab_size):
            raise ValueError("Token ID out of vocabulary range")

        embedded = self.embedding(input_ids)

        if attention_mask is not None:

            if not isinstance(attention_mask, torch.Tensor):
                raise TypeError("Attention mask must be a Tensor")

            if attention_mask.shape != input_ids.shape:
                raise ValueError("Attention mask shape mismatch")

            if attention_mask.device != input_ids.device:
                raise ValueError("Attention mask device mismatch")

            if not torch.all(
                (attention_mask == 0) | (attention_mask == 1)
            ):
                raise ValueError("Attention mask must contain only 0 and 1")

            mask = attention_mask.bool()
            lengths = mask.sum(dim=1)

            if torch.any(lengths < 1):
                raise ValueError("Every sequence needs at least one token")

            expected_mask = (
                torch.arange(
                    input_ids.shape[1],
                    device=input_ids.device
                ).unsqueeze(0)
                < lengths.unsqueeze(1)
            )

            if not torch.equal(mask, expected_mask):
                raise ValueError("Only right-padded masks are supported")

            packed = pack_padded_sequence(
                embedded,
                lengths.cpu(),
                batch_first=True,
                enforce_sorted=False
            )

            packed_output, _ = self.gru(packed)

            output, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
                total_length=input_ids.shape[1]
            )

        else:
            output, _ = self.gru(embedded)

        output = self.dropout(output)

        logits = self.output_layer(output)

        return logits

    def count_parameters(self):

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )

    def get_config(self):

        return {
            "vocab_size": self.vocab_size,
            "embedding_dim": self.embedding_dim,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout_rate,
            "pad_token_id": self.pad_token_id
        }
