import tempfile
from pathlib import Path

import torch

from nexamind_language_model import NexaMindLanguageModel
from nexamind_model_checkpoint import NexaMindModelCheckpoint


def run_tests():
    print("=== Model Checkpoint Tests ===")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "checkpoint.pt"

        model = NexaMindLanguageModel(vocab_size=100)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        checkpoint = NexaMindModelCheckpoint(path)

        # 1. Create checkpoint
        assert checkpoint.exists() is False
        print("PASS: Checkpoint Creation")

        # 2. Save checkpoint
        result = checkpoint.save(
            model, optimizer,
            epoch=5,
            global_step=100
        )
        assert result["success"] is True
        print("PASS: Checkpoint Save")

        # 3. File exists
        assert checkpoint.exists() is True
        print("PASS: File Existence")

        # 4. Load checkpoint
        new_model = NexaMindLanguageModel(vocab_size=100)
        loaded = checkpoint.load(new_model)
        assert loaded["success"] is True
        print("PASS: Checkpoint Load")

        # 5. Verify model weights
        for old, new in zip(
            model.parameters(),
            new_model.parameters()
        ):
            assert torch.equal(old, new)
        print("PASS: Model Weight Restore")

        # 6. Restore optimizer
        new_optimizer = torch.optim.Adam(
            new_model.parameters(), lr=0.001
        )
        loaded = checkpoint.load(new_model, new_optimizer)
        assert loaded["optimizer_restored"] is True
        print("PASS: Optimizer Restore")

        # 7. Restore training progress
        assert loaded["epoch"] == 5
        assert loaded["global_step"] == 100
        print("PASS: Training Progress")

        # 8. Restore history and metadata
        checkpoint.save(
            model,
            epoch=8,
            global_step=200,
            history=[{"loss": 1.5}],
            metadata={"project": "NexaMind"}
        )
        loaded = checkpoint.load(new_model)
        assert loaded["history"] == [{"loss": 1.5}]
        assert loaded["metadata"]["project"] == "NexaMind"
        print("PASS: History and Metadata")

        # 9. Missing checkpoint
        missing = NexaMindModelCheckpoint(
            Path(folder) / "missing.pt"
        )
        try:
            missing.load(model)
            assert False
        except FileNotFoundError:
            pass
        print("PASS: Missing File Handling")

        # 10. Delete checkpoint
        assert checkpoint.delete() is True
        assert checkpoint.exists() is False
        assert checkpoint.delete() is False
        print("PASS: Checkpoint Delete")

    print("=== ALL 10 TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
