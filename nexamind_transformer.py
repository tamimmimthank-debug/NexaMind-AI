import torch
import torch.nn as nn


class NexaMindTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model=128,
        nhead=4,
        num_layers=4,
        max_seq_len=256,
        dropout=0.1
    ):
        super().__init__()

        if vocab_size < 4:
            raise ValueError("vocab_size must be at least 4")

        if d_model <= 0 or d_model % nhead != 0:
            raise ValueError("d_model must be positive and divisible by nhead")

        if num_layers <= 0 or max_seq_len <= 0:
            raise ValueError("num_layers and max_seq_len must be positive")

        if not 0 <= dropout < 1:
            raise ValueError("dropout must be between 0 and 1")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len,
            d_model
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.final_norm = nn.LayerNorm(d_model)

        self.output_layer = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        self.output_layer.weight = self.token_embedding.weight

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids, targets=None):

        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")

        batch_size, seq_len = input_ids.shape

        if seq_len == 0 or seq_len > self.max_seq_len:
            raise ValueError("Invalid sequence length")

        if input_ids.dtype not in (
            torch.int32,
            torch.int64
        ):
            raise TypeError("input_ids must contain integer token IDs")

        if torch.any(input_ids < 0) or torch.any(
            input_ids >= self.vocab_size
        ):
            raise ValueError("Token ID outside vocabulary range")

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        x = self.dropout(x)

        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                dtype=torch.bool,
                device=input_ids.device
            ),
            diagonal=1
        )

        x = self.transformer(
            x,
            mask=causal_mask
        )

        x = self.final_norm(x)

        logits = self.output_layer(x)

        if targets is None:
            return logits

        if targets.shape != input_ids.shape:
            raise ValueError("targets must match input_ids shape")

        loss = nn.functional.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            targets.reshape(-1).long()
        )

        return {
            "logits": logits,
            "loss": loss
        }

    def count_parameters(self):
        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
