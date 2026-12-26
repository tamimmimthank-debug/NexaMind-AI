
import torch

from nexamind_transformer import NexaMindTransformer
from nexamind_language_model_trainer import (
    NexaMindLanguageModelTrainer
)


def run_tests():

    print("=== Transformer Trainer Integration Tests ===")

    torch.manual_seed(42)

    model = NexaMindTransformer(
        vocab_size=20,
        d_model=16,
        nhead=4,
        num_layers=1,
        max_seq_len=8,
        dropout=0.0
    )

    print("PASS: Transformer Creation")

    dataloader = [
        {
            "input_ids": torch.tensor([
                [2, 4, 5, 6],
                [2, 7, 8, 9]
            ]),
            "target_ids": torch.tensor([
                [4, 5, 6, 3],
                [7, 8, 9, 3]
            ]),
            "attention_mask": torch.ones(2, 4)
        },
        {
            "input_ids": torch.tensor([
                [2, 10, 11, 12],
                [2, 13, 14, 15]
            ]),
            "target_ids": torch.tensor([
                [10, 11, 12, 3],
                [13, 14, 15, 3]
            ]),
            "attention_mask": torch.ones(2, 4)
        }
    ]

    trainer = NexaMindLanguageModelTrainer(
        model=model,
        dataloader=dataloader,
        learning_rate=0.001,
        epochs=2,
        pad_token_id=0
    )

    print("PASS: Trainer Creation")

    result = trainer.train_epoch()

    assert result["steps"] == 2
    assert torch.isfinite(torch.tensor(result["loss"]))
    print("PASS: Transformer Training Epoch")

    training_result = trainer.train()

    assert training_result["training_successful"] is True
    assert training_result["epochs"] == 2
    print("PASS: Full Transformer Training")

    statistics = trainer.get_statistics()

    assert statistics["training_steps"] == 6
    assert statistics["final_loss"] is not None
    print("PASS: Training Statistics")

    print("=== ALL 5 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
