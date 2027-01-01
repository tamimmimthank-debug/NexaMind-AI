
import inspect
import os
import torch
import torch.nn as nn

from nexamind_model_checkpoint import NexaMindModelCheckpoint


class NexaMindLanguageModelTrainer:

    def __init__(
        self,
        model,
        dataloader,
        learning_rate=0.001,
        epochs=10,
        device=None,
        pad_token_id=0,
        max_grad_norm=1.0,
        checkpoint_path=None,
        auto_save=True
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
        self.start_epoch = 0
        self.resumed = False

        self.checkpoint = None

        if checkpoint_path is not None:
            self.checkpoint = NexaMindModelCheckpoint(
                checkpoint_path
            )

        elif auto_save and os.environ.get("NEXAMIND_STORAGE_DIR"):
            self.checkpoint = NexaMindModelCheckpoint()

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

    def save_checkpoint(self):

        if self.checkpoint is None:
            return False

        transformer = getattr(self.model, "transformer", None)
        layers = getattr(transformer, "layers", None)
        first_layer = layers[0] if layers is not None and len(layers) > 0 else None
        attention = getattr(first_layer, "self_attn", None)

        metadata = {
            "model_class": self.model.__class__.__name__,
            "vocab_size": self.model.vocab_size,
            "d_model": getattr(self.model, "d_model", None),
            "nhead": getattr(attention, "num_heads", None),
            "num_layers": len(layers) if layers is not None else None,
            "max_seq_len": getattr(self.model, "max_seq_len", None),
            "dropout": getattr(
                getattr(self.model, "dropout", None),
                "p",
                None
            )
        }

        return self.checkpoint.save(
            model=self.model,
            optimizer=self.optimizer,
            epoch=self.start_epoch,
            global_step=self.training_steps,
            history=self.history,
            metadata=metadata
        )

    def load_checkpoint(self):

        if self.checkpoint is None:
            raise RuntimeError("Checkpoint storage is not configured")

        result = self.checkpoint.load(
            model=self.model,
            optimizer=self.optimizer,
            map_location=self.device
        )

        if result["metadata"].get("vocab_size") != self.model.vocab_size:
            raise ValueError("Checkpoint vocabulary size mismatch")

        if not isinstance(result["history"], list):
            raise ValueError("Invalid checkpoint training history")

        self.history = result["history"]
        self.training_steps = result["global_step"]
        self.start_epoch = result["epoch"]
        self.resumed = True

        return result

    def train(self):

        if not self.resumed:
            self.history = []
            self.start_epoch = 0

        for epoch in range(
            self.start_epoch + 1,
            self.epochs + 1
        ):

            result = self.train_epoch()

            record = {
                "epoch": epoch,
                "loss": result["loss"],
                "steps": result["steps"],
                "tokens": result["tokens"]
            }

            self.history.append(record)
            self.start_epoch = epoch

            print(
                f"Epoch {epoch}/{self.epochs} "
                f"- Loss: {result['loss']:.6f}"
            )

            if self.checkpoint is not None:
                self.save_checkpoint()

        return {
            "training_successful": True,
            "epochs": len(self.history),
            "training_steps": self.training_steps,
            "final_loss": (
                self.history[-1]["loss"]
                if self.history else None
            ),
            "checkpoint_saved": self.checkpoint is not None,
            "history": self.get_history()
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
            "device": str(self.device),
            "checkpoint_configured": self.checkpoint is not None,
            "resumed": self.resumed
        }
