
import inspect
import torch
import torch.nn as nn


class NexaMindLanguageModelTrainer:

    def __init__(
        self,
        model,
        dataloader,
        learning_rate=0.001,
        epochs=10,
        device=None,
        pad_token_id=0,
        max_grad_norm=1.0
    ):
        if model is None:
            raise ValueError("Model cannot be None")

        if dataloader is None:
            raise ValueError("DataLoader cannot be None")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive")

        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
            raise ValueError("Epochs must be a positive integer")

        if max_grad_norm <= 0:
            raise ValueError("Gradient norm must be positive")

        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool):
            raise ValueError("Invalid padding token ID")

        if not hasattr(model, "vocab_size"):
            raise ValueError("Model must define vocab_size")

        if not 0 <= pad_token_id < model.vocab_size:
            raise ValueError("Padding token ID out of range")

        self.device = torch.device(
            device if device else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model = model.to(self.device)
        self.dataloader = dataloader
        self.epochs = epochs
        self.pad_token_id = pad_token_id
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.criterion = nn.CrossEntropyLoss(
            ignore_index=pad_token_id
        )

        self.history = []
        self.training_steps = 0

        parameters = inspect.signature(
            self.model.forward
        ).parameters

        self.uses_transformer_targets = (
            "targets" in parameters
        )

    def _get_logits(self, input_ids, attention_mask):

        if self.uses_transformer_targets:
            output = self.model(input_ids)
        else:
            output = self.model(
                input_ids,
                attention_mask
            )

        if isinstance(output, dict):
            if "logits" not in output:
                raise ValueError(
                    "Model output dictionary must contain logits"
                )
            output = output["logits"]

        if not torch.is_tensor(output):
            raise TypeError("Model must return a logits tensor")

        if output.ndim != 3:
            raise ValueError(
                "Logits must have shape [batch, sequence, vocab]"
            )

        if output.shape[-1] != self.model.vocab_size:
            raise ValueError("Logits vocabulary size mismatch")

        return output

    def train_epoch(self):

        self.model.train()

        total_loss = 0.0
        total_tokens = 0
        successful_steps = 0

        for batch in self.dataloader:

            required_keys = (
                "input_ids",
                "target_ids",
                "attention_mask"
            )

            if not isinstance(batch, dict):
                raise TypeError("Each batch must be a dictionary")

            for key in required_keys:
                if key not in batch:
                    raise ValueError(
                        f"Batch is missing required key: {key}"
                    )

            input_ids = batch["input_ids"].to(self.device)
            target_ids = batch["target_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)

            if input_ids.shape != target_ids.shape:
                raise ValueError(
                    "Input and target shapes must match"
                )

            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "Attention mask shape must match input IDs"
                )

            self.optimizer.zero_grad()

            logits = self._get_logits(
                input_ids,
                attention_mask
            )

            if logits.shape[:2] != target_ids.shape:
                raise ValueError(
                    "Logits and target sequence shapes do not match"
                )

            loss = self.criterion(
                logits.reshape(-1, self.model.vocab_size),
                target_ids.reshape(-1).long()
            )

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.max_grad_norm
            )

            self.optimizer.step()

            valid_tokens = int(
                (target_ids != self.pad_token_id).sum().item()
            )

            total_loss += loss.item() * valid_tokens
            total_tokens += valid_tokens

            successful_steps += 1
            self.training_steps += 1

        if successful_steps == 0:
            raise RuntimeError("DataLoader produced no training batches")

        average_loss = (
            total_loss / total_tokens
            if total_tokens > 0 else 0.0
        )

        return {
            "loss": average_loss,
            "steps": successful_steps,
            "tokens": total_tokens
        }

    def train(self):

        self.history = []

        for epoch in range(1, self.epochs + 1):

            result = self.train_epoch()

            record = {
                "epoch": epoch,
                "loss": result["loss"],
                "steps": result["steps"],
                "tokens": result["tokens"]
            }

            self.history.append(record)

            print(
                f"Epoch {epoch}/{self.epochs} "
                f"- Loss: {result['loss']:.6f}"
            )

        return {
            "training_successful": True,
            "epochs": self.epochs,
            "training_steps": self.training_steps,
            "final_loss": self.history[-1]["loss"],
            "history": self.history
        }

    def get_history(self):
        return list(self.history)

    def get_statistics(self):

        return {
            "epochs": len(self.history),
            "training_steps": self.training_steps,
            "final_loss": (
                self.history[-1]["loss"]
                if self.history else None
            ),
            "device": str(self.device)
        }
